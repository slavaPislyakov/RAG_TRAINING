import Perplexity from '@perplexity-ai/perplexity_ai';
import { RAGResponse } from '../types';
import { BM25Service } from './bm25.service';
import { EmbeddingService } from './embedding.service';
import { log } from './logger.service';
import { RerankerService } from './reranker.service';
import { HybridSearchService } from './search.service';
import { VectorStore } from './vector-store.service';

export type RAGModel = 'sonar' | 'sonar-pro' | 'sonar-reasoning-pro';

export interface RAGOptions {
  model?: RAGModel;
  topK?: number;
  minScore?: number;
  /** Включить re-ranking результатов через cross-encoder. */
  reranking?: boolean;
  /** Сколько результатов оставить после re-ranking. По умолчанию = topK. */
  rerankTopN?: number;
  /** Во сколько раз больше кандидатов запросить у поиска. По умолчанию 3.
   *  Используется и для reranking, и для гибридного поиска. */
  candidateMultiplier?: number;
  /** Имя reranker-модели HuggingFace (ONNX). По умолчанию onnx-community/bge-reranker-v2-m3-ONNX. */
  rerankerModel?: string;
  /** Включить гибридный поиск (BM25 + векторный). По умолчанию выключен. */
  hybridSearch?: boolean;
  /** Вес векторного поиска в гибридном score (0..1). Вес BM25 = (1 - alpha). По умолчанию 0.7. */
  searchAlpha?: number;
}

export type RAGStreamEvent =
  | { type: 'sources'; sources: RAGResponse['sources'] }
  | { type: 'token'; text: string }
  | { type: 'done'; answer: string };

export class RAGService {
  private client: Perplexity;
  private embeddingService: EmbeddingService;
  private vectorStore: VectorStore;
  private reranker: RerankerService;
  private bm25: BM25Service | null;
  private hybridSearch: HybridSearchService | null = null;
  private model: RAGModel = 'sonar-pro'; // Sonar Pro для лучшего анализа контекста
  private topK: number = 5;
  private minScore: number = 0.3; // Повышен порог для отсева нерелевантных результатов
  private avgScoreThreshold: number = 0.35; // Средний score должен быть выше этого значения
  private reranking: boolean = false; // Re-ranking по умолчанию выключен
  private rerankTopN: number = 5; // Сколько результатов оставить после rerank
  private candidateMultiplier: number = 3; // Запрашивать в N раз больше кандидатов
  private hybridSearchEnabled: boolean = false; // Гибридный поиск по умолчанию выключен
  private searchAlpha: number = 0.7; // Вес векторного поиска в гибридном score

  constructor(vectorStore: VectorStore, apiKey?: string, options?: RAGOptions, bm25?: BM25Service) {
    this.client = new Perplexity({
      apiKey: apiKey || process.env.PERPLEXITY_API_KEY
    });
    this.embeddingService = new EmbeddingService(apiKey);
    this.vectorStore = vectorStore;
    this.bm25 = bm25 ?? null;
    this.reranker = options?.rerankerModel
      ? new RerankerService(options.rerankerModel)
      : new RerankerService();
    
    if (options?.model) {
      this.model = options.model;
    }
    if (options?.topK) {
      this.topK = options.topK;
    }
    if (options?.minScore) {
      this.minScore = options.minScore;
    }
    if (options?.reranking !== undefined) {
      this.reranking = options.reranking;
    }
    if (options?.rerankTopN !== undefined) {
      this.rerankTopN = options.rerankTopN;
    }
    if (options?.candidateMultiplier !== undefined) {
      this.candidateMultiplier = options.candidateMultiplier;
    }
    if (options?.hybridSearch !== undefined) {
      this.hybridSearchEnabled = options.hybridSearch;
    }
    if (options?.searchAlpha !== undefined) {
      this.searchAlpha = options.searchAlpha;
    }

    // Создаём гибридный поиск, только если BM25 передан и опция включена.
    // Lazy: сам сервис не падает, если bm25 нет — fallback на векторный поиск.
    if (this.bm25 && this.hybridSearchEnabled) {
      this.hybridSearch = new HybridSearchService(this.vectorStore, this.bm25);
    }
  }

  /**
   * Подготавливает сообщения для LLM на основе поиска релевантных чанков.
   * Возвращает null, если релевантных чанков нет.
   */
  private async prepareMessages(
    query: string,
    chatHistory: Array<{role: 'user' | 'assistant', content: string}> | undefined,
    options: RAGOptions | undefined
  ): Promise<{ messages: Array<{role: 'system' | 'user' | 'assistant', content: string}>; sources: RAGResponse['sources'] } | null> {
    const topK = options?.topK ?? this.topK;
    const minScore = options?.minScore ?? this.minScore;
    const reranking = options?.reranking ?? this.reranking;
    const rerankTopN = options?.rerankTopN ?? this.rerankTopN ?? topK;
    const candidateMultiplier = options?.candidateMultiplier ?? this.candidateMultiplier;
    const hybridSearch = options?.hybridSearch ?? this.hybridSearchEnabled;
    const searchAlpha = options?.searchAlpha ?? this.searchAlpha;
    // Запрашиваем больше кандидатов, чтобы downstream-этап (rerank / гибрид) было из чего выбирать
    const searchTopK = (reranking || hybridSearch) ? topK * candidateMultiplier : topK;
    
    log.rag('search_started', { 
      query: query.substring(0, 100), 
      chunksInStore: this.vectorStore.getAllChunks().length,
      reranking,
      hybridSearch,
      searchAlpha,
      searchTopK 
    });
    
    // 1. Генерируем эмбеддинг для запроса
    const queryEmbedding = await this.embeddingService.embedQuery(query);
    log.rag('query_embedding_created', { dimensions: queryEmbedding.length });

    // 2. Ищем релевантные чанки:
    //    - если включён гибридный поиск и BM25Service доступен — HybridSearchService
    //      (он сам берёт searchTopK кандидатов из обоих методов и объединяет);
    //    - иначе — чисто векторный поиск.
    let searchResults: Awaited<ReturnType<typeof this.vectorStore.search>>;
    if (hybridSearch && this.hybridSearch) {
      searchResults = await this.hybridSearch.search(query, queryEmbedding, searchTopK, {
        alpha: searchAlpha,
      });
    } else {
      searchResults = await this.vectorStore.search(queryEmbedding, searchTopK);
    }
    log.rag('search_completed', { 
      resultsCount: searchResults.length,
      scores: searchResults.map(r => r.score.toFixed(3))
    });
    
    const filteredResults = searchResults.filter(r => r.score >= minScore);
    log.rag('results_filtered', { 
      minScore, 
      beforeFilter: searchResults.length, 
      afterFilter: filteredResults.length 
    });

    // 3. Re-ranking cross-encoder'ом (если включён). До проверки avgScore —
    //    reranker может поднять среднюю релевантность и наоборот.
    let finalResults = filteredResults;
    if (reranking && filteredResults.length > 0) {
      log.rag('rerank_started', { candidates: filteredResults.length, topN: rerankTopN });
      finalResults = await this.reranker.rerank(query, filteredResults, rerankTopN);
    }

    const avgScore = finalResults.length > 0 
      ? finalResults.reduce((sum, r) => sum + r.score, 0) / finalResults.length 
      : 0;
    log.rag('results_scored', { 
      avgScore: avgScore.toFixed(3),
      count: finalResults.length,
      reranked: reranking 
    });
    
    // Проверяем, есть ли релевантные результаты с достаточным средним score
    if (finalResults.length === 0 || avgScore < this.avgScoreThreshold) {
      log.rag('no_relevant_chunks', { minScore, avgScore: avgScore.toFixed(3), threshold: this.avgScoreThreshold });
      return null;
    }

    // 4. Формируем контекст из найденных чанков с метаданными
    const context = finalResults
      .map((result, index) => {
        const metadata = result.chunk.metadata;
        const sourceInfo = metadata?.source === 'pdf' 
          ? ` (стр. ${metadata?.pageNumber || '?'}, документ: ${metadata?.documentTitle || 'без названия'})` 
          : '';
        return `[${index + 1}]${sourceInfo}\n${result.chunk.text}`;
      })
      .join('\n\n');

    log.rag('context_prepared', { 
      contextLength: context.length,
      sourcesCount: finalResults.length 
    });
    
    // 4. System prompt
    const systemPrompt = `Ты — помощник по документу о паттернах проектирования JavaScript.

ПРАВИЛА ОТВЕТОВ:

1. Вопросы ПО ТЕМЕ документа (паттерны, JavaScript, код):
   - Ищи информацию в контексте ниже
   - Отвечай подробно, цитируя контекст [1], [2]...
   - Если просят КОД — ищи примеры кода в контексте и показывай их
   - Если просят реализацию — показывай код из контекста
   - Не отказывайся отвечать, если информация есть в контексте

2. Вопросы ВНЕ ТЕМЫ (погода, новости, политика, спорт):
   - Отвечай: "Документ не содержит информации по этому вопросу."

ВАЖНО:
- Если пользователь просит "покажи реализацию" или "покажи код" — ищи код в контексте
- Не говори "нет информации", если она есть в контексте ниже
- Контекст содержит всю книгу, там есть примеры кода

Контекст:
---
${context}
---`;

    // Формируем сообщения с историей чата
    const messages: Array<{role: 'system' | 'user' | 'assistant', content: string}> = [
      { role: 'system', content: systemPrompt }
    ];
    
    // Добавляем историю чата (если есть), пропуская сообщения в неправильном порядке
    if (chatHistory && chatHistory.length > 0) {
      // Пропускаем сообщения assistant в начале истории (не должно быть после system)
      let startIndex = 0;
      while (startIndex < chatHistory.length && chatHistory[startIndex].role === 'assistant') {
        startIndex++;
      }
      
      for (let i = startIndex; i < chatHistory.length; i++) {
        messages.push({
          role: chatHistory[i].role,
          content: chatHistory[i].content
        });
      }
    }
    
    // Добавляем текущий вопрос
    messages.push({ role: 'user', content: query });

    return {
      messages,
      sources: finalResults.map(result => ({
        text: result.chunk.text,
        score: result.score,
        rerankScore: result.rerankScore,
        vectorScore: result.vectorScore,
        bm25Score: result.bm25Score,
        hybridScore: result.hybridScore,
        metadata: result.chunk.metadata
      }))
    };
  }

  /**
   * Генерирует ответ на основе контекста из документа
   * @param query Вопрос пользователя
   * @param chatHistory История чата для контекста
   * @param options Опции генерации (переопределяют defaults)
   * @returns Ответ с источниками
   */
  async generateAnswer(query: string, chatHistory?: Array<{role: 'user' | 'assistant', content: string}>, options?: RAGOptions): Promise<RAGResponse> {
    const model = options?.model ?? this.model;
    
    const prepared = await this.prepareMessages(query, chatHistory, options);
    
    if (prepared === null) {
      return {
        answer: 'Я не знаю ответ на данный вопрос. В загруженном документе нет информации по этой теме.',
        sources: []
      };
    }

    const { messages, sources } = prepared;

    try {
      log.rag('generation_started', { model, messagesCount: messages.length });
      
      const response = await this.client.chat.completions.create({
        model: model,
        messages: messages,
        temperature: 0,
        max_tokens: 2048
      });

      // Извлекаем текст ответа
      const messageContent = response.choices[0]?.message?.content;
      const answer = typeof messageContent === 'string' 
        ? messageContent 
        : 'Не удалось сгенерировать ответ.';

      log.rag('generation_completed', { 
        answerLength: answer.length,
        sourcesCount: sources.length 
      });

      return { answer, sources };
    } catch (error) {
      log.error('Error generating answer', { 
        error: error instanceof Error ? error.message : String(error) 
      });
      throw error;
    }
  }

  /**
   * Стримит ответ токенами. Сначала отдаёт источники, затем токены, в конце — полный ответ.
   * @param query Вопрос пользователя
   * @param chatHistory История чата для контекста
   * @param options Опции генерации
   * @param signal AbortSignal для отмены генерации
   */
  async *generateAnswerStream(
    query: string,
    chatHistory?: Array<{role: 'user' | 'assistant', content: string}>,
    options?: RAGOptions,
    signal?: AbortSignal
  ): AsyncGenerator<RAGStreamEvent> {
    const model = options?.model ?? this.model;
    
    const prepared = await this.prepareMessages(query, chatHistory, options);
    
    if (prepared === null) {
      const fallback = 'Я не знаю ответ на данный вопрос. В загруженном документе нет информации по этой теме.';
      yield { type: 'sources', sources: [] };
      yield { type: 'token', text: fallback };
      yield { type: 'done', answer: fallback };
      return;
    }

    const { messages, sources } = prepared;

    // Сначала отдаём источники, чтобы фронт мог их показать до начала токенов
    yield { type: 'sources', sources };

    try {
      log.rag('stream_generation_started', { model, messagesCount: messages.length });
      
      const stream = await this.client.chat.completions.create({
        model: model,
        messages: messages,
        temperature: 0,
        max_tokens: 2048,
        stream: true,
        stream_mode: 'full'
      });

      let fullAnswer = '';

      for await (const chunk of stream) {
        // Отмена генерации клиентом
        if (signal?.aborted) {
          stream.controller.abort();
          break;
        }

        const delta = chunk.choices?.[0]?.delta?.content;
        if (typeof delta === 'string' && delta.length > 0) {
          fullAnswer += delta;
          yield { type: 'token', text: delta };
        }
      }

      log.rag('stream_generation_completed', { 
        answerLength: fullAnswer.length,
        sourcesCount: sources.length 
      });

      yield { type: 'done', answer: fullAnswer };
    } catch (error) {
      log.error('Error streaming answer', { 
        error: error instanceof Error ? error.message : String(error) 
      });
      throw error;
    }
  }

  /**
   * Устанавливает модель для генерации ответов
   */
  setModel(model: RAGModel): void {
    this.model = model;
  }

  /**
   * Возвращает текущую модель
   */
  getModel(): RAGModel {
    return this.model;
  }
}
