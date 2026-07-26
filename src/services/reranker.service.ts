import { AutoModelForSequenceClassification, AutoTokenizer } from '@huggingface/transformers';
import type { PreTrainedModel, PreTrainedTokenizer } from '@huggingface/transformers';
import { SearchResult } from '../types';
import { log } from './logger.service';

/**
 * Re-ranking результатов векторного поиска через cross-encoder.
 *
 * По умолчанию используется мультиязычная модель `onnx-community/bge-reranker-v2-m3-ONNX`
 * (BAAI/bge-reranker-v2-m3, 100+ языков включая русский). Для англоязычных документов
 * можно переключиться на более лёгкую `Xenova/bge-reranker-base` через env RERANKER_MODEL.
 *
 * Модель загружается один раз (lazy) и кешируется. На CPU используется квантование q8
 * (~570 МБ для v2-m3, ~100 МБ для base). Если инициализация не удалась — сервис
 * отключается и rerank() возвращает исходный порядок (graceful fallback).
 */
export class RerankerService {
  private tokenizer: PreTrainedTokenizer | null = null;
  private model: PreTrainedModel | null = null;
  private initPromise: Promise<boolean> | null = null;
  private initFailed = false;

  private readonly modelName: string;
  private readonly dtype: string;
  private readonly batchSize: number;

  /** Сервис готов к работе (модель загружена). */
  get isEnabled(): boolean {
    return this.model !== null && this.tokenizer !== null && !this.initFailed;
  }

  constructor(
    modelName: string = 'onnx-community/bge-reranker-v2-m3-ONNX',
    options?: { dtype?: string; batchSize?: number },
  ) {
    this.modelName = modelName;
    this.dtype = options?.dtype ?? 'q8';
    this.batchSize = options?.batchSize ?? 8;
  }

  /**
   * Lazy-инициализация модели и токенизатора.
   * Потокобезопасно (повторные вызовы возвращают тот же promise).
   * @returns true, если модель готова к работе; false — при ошибке.
   */
  private async init(): Promise<boolean> {
    if (this.model && this.tokenizer) {
      return true;
    }
    if (this.initFailed) {
      return false;
    }
    if (this.initPromise) {
      return this.initPromise;
    }

    this.initPromise = (async () => {
      try {
        log.info('Reranker: loading model', { model: this.modelName, dtype: this.dtype });
        this.tokenizer = await AutoTokenizer.from_pretrained(this.modelName);
        this.model = await AutoModelForSequenceClassification.from_pretrained(this.modelName, {
          dtype: this.dtype as 'q8' | 'fp32' | 'fp16',
        });
        log.info('Reranker: model loaded', { model: this.modelName, dtype: this.dtype });
        return true;
      } catch (error) {
        this.initFailed = true;
        log.error('Reranker: model load failed, reranking disabled', {
          model: this.modelName,
          error: error instanceof Error ? error.message : String(error),
        });
        return false;
      } finally {
        this.initPromise = null;
      }
    })();

    return this.initPromise;
  }

  /**
   * Переранжирует результаты поиска cross-encoder'ом.
   * Каждый чанк оценивается как пара (query, chunk.text); модель отдаёт logit,
   * который нормализуется сигмоидой в диапазон 0..1.
   *
   * Поведение при отключении/ошибке: возвращает исходный массив без изменений
   * (graceful fallback).
   *
   * @param query Запрос пользователя
   * @param results Результаты векторного поиска (уже отфильтрованные по minScore)
   * @param topN Сколько результатов вернуть. По умолчанию — все.
   * @returns Отсортированный по rerankScore массив с заполненным полем rerankScore.
   */
  async rerank(query: string, results: SearchResult[], topN?: number): Promise<SearchResult[]> {
    if (results.length === 0) {
      return results;
    }

    const ready = await this.init();
    if (!ready || !this.model || !this.tokenizer) {
      // Fallback: возвращаем исходный порядок, rerankScore не проставляем
      return results;
    }

    try {
      const scores = await this.scorePairs(query, results.map(r => r.chunk.text));

      const scored = results.map((result, index) => ({
        ...result,
        rerankScore: scores[index],
      }));

      scored.sort((a, b) => (b.rerankScore ?? 0) - (a.rerankScore ?? 0));

      const limit = topN && topN > 0 ? topN : scored.length;
      const top = scored.slice(0, limit);

      log.rag('rerank_completed', {
        candidates: results.length,
        returned: top.length,
        scores: top.map(r => (r.rerankScore ?? 0).toFixed(3)),
      });

      return top;
    } catch (error) {
      log.error('Reranker: rerank failed, returning original order', {
        error: error instanceof Error ? error.message : String(error),
      });
      return results;
    }
  }

  /**
   * Прогоняет пары (query, text) через модель батчами и возвращает
   * массив сигмоид-нормализованных скоров (0..1) для каждого текста.
   */
  private async scorePairs(query: string, texts: string[]): Promise<number[]> {
    const scores: number[] = new Array(texts.length).fill(0);

    for (let start = 0; start < texts.length; start += this.batchSize) {
      const batchTexts = texts.slice(start, start + this.batchSize);
      const batchQueries = batchTexts.map(() => query);

      const inputs = this.tokenizer!(batchQueries, {
        text_pair: batchTexts,
        padding: true,
        truncation: true,
      });

      const output = await this.model!(inputs);
      const logits = (output.logits.data as Float32Array | number[]);

      for (let i = 0; i < batchTexts.length; i++) {
        const logit = Number(logits[i]);
        scores[start + i] = sigmoid(logit);
      }
    }

    return scores;
  }
}

/** Сигмоида: нормализует logit reranker'а в диапазон 0..1. */
function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}
