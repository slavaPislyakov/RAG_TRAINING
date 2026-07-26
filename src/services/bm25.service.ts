import bm25Factory, { BM25Engine, PrepTask } from 'wink-bm25-text-search';
import { ChunkWithEmbedding } from '../types';
import { log } from './logger.service';

export interface BM25Result {
  chunkId: string;
  score: number;
}

/**
 * BM25-полнотекстовый поиск на базе `wink-bm25-text-search`.
 *
 * Особенности:
 * - Один BM25-движок на документ, кешируется в `Map<documentId, engine>`.
 *   Это позволяет не перестраивать индекс при переключении активного документа.
 * - Токенизация — собственная (Unicode-aware), без тяжёлых NLP-зависимостей.
 *   Корректно работает с кириллицей и латиницей; код-токены (camelCase, snake_case)
 *   сплитятся по не-буквам/не-цифрам.
 * - Score нормализуется к [0,1] min-max по результатам запроса — для взвешенного
 *   объединения с векторным поиском.
 * - Graceful fallback: если индекс для документа не построен — search() возвращает [].
 */
export class BM25Service {
  private engines: Map<string, BM25Engine> = new Map();
  /** chunkId -> documentId (для обратного маппинга при поиске) */
  private chunkIndex: Map<string, string> = new Map();
  private activeDocumentId: string | null = null;

  /** Хотя бы один индекс построен. */
  get isEnabled(): boolean {
    return this.engines.size > 0;
  }

  /**
   * Строит BM25-индекс для документа. Если индекс уже есть — перестраивает.
   */
  buildIndex(documentId: string, chunks: ChunkWithEmbedding[]): void {
    if (!documentId || chunks.length === 0) {
      log.warn('BM25: buildIndex skipped (empty documentId or chunks)', { documentId, chunksCount: chunks.length });
      return;
    }

    const engine = bm25Factory();
    engine.defineConfig({ fldWeights: { text: 1 } });
    engine.definePrepTasks([tokenize]);

    for (const chunk of chunks) {
      engine.addDoc({ text: chunk.text }, chunk.id);
      this.chunkIndex.set(chunk.id, documentId);
    }

    engine.consolidate();
    this.engines.set(documentId, engine);

    log.info('BM25: index built', { documentId, chunksCount: chunks.length });
  }

  /**
   * Устанавливает активный документ (для поиска без явного documentId).
   */
  setActiveDocument(documentId: string | null): void {
    this.activeDocumentId = documentId;
  }

  getActiveDocument(): string | null {
    return this.activeDocumentId;
  }

  /**
   * Проверяет, построен ли индекс для документа.
   */
  hasIndex(documentId: string): boolean {
    return this.engines.has(documentId);
  }

  /**
   * Удаляет индекс документа.
   */
  removeDocument(documentId: string): boolean {
    const deleted = this.engines.delete(documentId);
    if (deleted && this.activeDocumentId === documentId) {
      this.activeDocumentId = null;
    }
    return deleted;
  }

  /**
   * Очищает все индексы.
   */
  clear(): void {
    this.engines.clear();
    this.chunkIndex.clear();
    this.activeDocumentId = null;
  }

  /**
   * Ищет top-K чанков по BM25.
   * @param query Запрос (сырой текст)
   * @param topK Сколько результатов вернуть
   * @param documentId Если указан — поиск по этому документу, иначе по активному
   * @returns Массив `{ chunkId, score }` с score, нормализованным к [0,1].
   *          Пустой массив, если индекс не построен или ничего не найдено.
   */
  async search(query: string, topK: number, documentId?: string): Promise<BM25Result[]> {
    const targetDocId = documentId ?? this.activeDocumentId;
    if (!targetDocId) {
      return [];
    }

    const engine = this.engines.get(targetDocId);
    if (!engine) {
      return [];
    }

    try {
      const raw = engine.search(query, topK);
      if (!raw || raw.length === 0) {
        return [];
      }

      const scores = raw.map(([, score]) => score);
      const max = Math.max(...scores);
      const min = Math.min(...scores);
      const range = max - min;

      return raw.map(([id, score]) => ({
        chunkId: String(id),
        // min-max нормализация к [0,1]; если все score одинаковые — берём max (1.0)
        score: range > 0 ? (score - min) / range : 1.0,
      }));
    } catch (error) {
      log.error('BM25: search failed', { error: error instanceof Error ? error.message : String(error) });
      return [];
    }
  }
}

/**
 * Токенизатор для BM25: Unicode-aware, без внешних NLP-зависимостей.
 * - lower-case
 * - сплит по не-буквам/не-цифрам (с учётом Unicode для кириллицы)
 * - фильтр токенов длиной < 2
 *
 * Возвращает массив токенов — формат, ожидаемый wink-bm25 `definePrepTasks`.
 */
const tokenize: PrepTask = (text: string): string[] => {
  if (!text) return [];
  const lower = text.toLowerCase();
  // \p{L} — любая буква Unicode (включая кириллицу), \p{N} — любая цифра.
  // Сplit по всему, что не буква/цифра. Символы '_' тоже считаем разделителем
  // (чтобы snake_case токены разделялись).
  const tokens = lower.split(/[^\p{L}\p{N}]+/u);
  return tokens.filter(t => t.length >= 2);
};
