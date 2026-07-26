import { SearchResult } from '../types';
import { log } from './logger.service';
import { BM25Service } from './bm25.service';
import { VectorStore } from './vector-store.service';

export interface HybridSearchOptions {
  /** Вес векторного поиска в итоговом score. Вес BM25 = (1 - alpha). По умолч. 0.7. */
  alpha?: number;
  /** Сколько кандидатов запросить у каждого поиска. По умолч. равно topK (без расширения). */
  candidateMultiplier?: number;
  /** ID документа для поиска. Если не указан — активный документ. */
  documentId?: string;
}

/**
 * Гибридный поиск: объединяет векторный (косинусное сходство) и BM25 (полнотекстовый)
 * результаты с взвешенным финальным score.
 *
 * Алгоритм:
 * 1. Параллельно: vectorStore.search(...) и bm25.search(...) с расширенным topK.
 * 2. Нормализация score к [0,1]:
 *    - векторный — уже косинус в [0,1] (для типичных эмбеддингов), дополнительно min-max.
 *    - BM25 — min-max (см. bm25.service.ts).
 * 3. Объединение по chunkId: finalScore = alpha * vectorScore + (1-alpha) * bm25Score.
 *    Чанки, найденные только одним из методов, получают score=0 для отсутствующего.
 * 4. Сортировка по finalScore, возврат top-K.
 *
 * Fallback: если BM25-индекс не построен — возвращается чисто векторный результат.
 */
export class HybridSearchService {
  constructor(
    private readonly vectorStore: VectorStore,
    private readonly bm25: BM25Service,
  ) {}

  async search(
    query: string,
    queryEmbedding: number[],
    topK: number,
    options: HybridSearchOptions = {},
  ): Promise<SearchResult[]> {
    const alpha = clamp(options.alpha ?? 0.7, 0, 1);
    const multiplier = options.candidateMultiplier && options.candidateMultiplier > 1
      ? options.candidateMultiplier
      : 1;
    const documentId = options.documentId;
    const candidateK = Math.max(topK, Math.round(topK * multiplier));

    // 1. Параллельный поиск
    const [vectorResults, bm25Results] = await Promise.all([
      this.vectorStore.search(queryEmbedding, candidateK, documentId),
      this.bm25.search(query, candidateK, documentId),
    ]);

    log.rag('hybrid_search_raw', {
      vectorCount: vectorResults.length,
      bm25Count: bm25Results.length,
      alpha,
      candidateK,
    });

    // Fallback: BM25 пуст (нет индекса) — отдаём векторный результат как есть
    if (bm25Results.length === 0) {
      return vectorResults.slice(0, topK);
    }

    // 2. Нормализация векторных score к [0,1] (min-max)
    const vectorScores = vectorResults.map(r => r.score);
    const vMax = vectorScores.length > 0 ? Math.max(...vectorScores) : 0;
    const vMin = vectorScores.length > 0 ? Math.min(...vectorScores) : 0;
    const vRange = vMax - vMin;

    const vectorByChunkId = new Map<string, { chunk: SearchResult['chunk']; raw: number; norm: number }>();
    for (const r of vectorResults) {
      const norm = vRange > 0 ? (r.score - vMin) / vRange : 1.0;
      vectorByChunkId.set(r.chunk.id, { chunk: r.chunk, raw: r.score, norm });
    }

    // BM25 уже нормализован к [0,1] в BM25Service
    const bm25ByChunkId = new Map<string, number>();
    for (const r of bm25Results) {
      bm25ByChunkId.set(r.chunkId, r.score);
    }

    // 3. Объединение всех уникальных chunkId
    const allChunkIds = new Set<string>([...vectorByChunkId.keys(), ...bm25ByChunkId.keys()]);

    const combined: SearchResult[] = [];
    for (const chunkId of allChunkIds) {
      const v = vectorByChunkId.get(chunkId);
      const vScore = v?.norm ?? 0;
      const bScore = bm25ByChunkId.get(chunkId) ?? 0;
      const hybridScore = alpha * vScore + (1 - alpha) * bScore;

      // Чанк берём из векторного результата (там есть полный объект); если BM25 нашёл
      // чанк, которого нет в векторном topK — берём его из активного документа VectorStore.
      let chunk = v?.chunk;
      if (!chunk) {
        const docId = documentId ?? this.vectorStore.getDocumentId();
        if (docId) {
          const docChunks = this.vectorStore.getDocumentChunks(docId);
          chunk = docChunks.find(c => c.id === chunkId);
        }
      }
      if (!chunk) continue;

      combined.push({
        chunk,
        // В score кладём hybridScore — чтобы downstream-фильтрация (minScore, avgScore)
        // и reranking работали с единой метрикой.
        score: hybridScore,
        vectorScore: v?.raw,
        bm25Score: bScore,
        hybridScore,
      });
    }

    // 4. Сортировка по гибридному score
    combined.sort((a, b) => (b.hybridScore ?? 0) - (a.hybridScore ?? 0));

    const top = combined.slice(0, topK);

    log.rag('hybrid_search_completed', {
      combinedCount: combined.length,
      returned: top.length,
      vectorScores: top.map(r => (r.vectorScore ?? 0).toFixed(3)),
      bm25Scores: top.map(r => (r.bm25Score ?? 0).toFixed(3)),
      hybridScores: top.map(r => (r.hybridScore ?? 0).toFixed(3)),
    });

    return top;
  }
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(Math.max(value, min), max);
}
