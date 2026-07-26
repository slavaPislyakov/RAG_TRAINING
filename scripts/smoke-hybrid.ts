import { BM25Service } from '../src/services/bm25.service';
import { HybridSearchService } from '../src/services/search.service';
import { VectorStore } from '../src/services/vector-store.service';
import { ChunkWithEmbedding } from '../src/types';

// Простые «эмбеддинги»: 3-мерные векторы, косинусное сходство которых
// коррелирует с наличием ключевых слов.
// c1 — Singleton (вектор [1, 0, 0])
// c2 — Factory  (вектор [0, 1, 0])
// c3 — Observer (вектор [0, 0, 1])
// c4 — Singleton EN   (вектор [1, 0, 0])
const chunks: ChunkWithEmbedding[] = [
  { id: 'c1', text: 'Паттерн Singleton гарантирует один экземпляр класса.', embedding: [1, 0, 0], metadata: {} },
  { id: 'c2', text: 'Factory Method создаёт объекты без указания класса.', embedding: [0, 1, 0], metadata: {} },
  { id: 'c3', text: 'Observer позволяет подписываться на изменения.', embedding: [0, 0, 1], metadata: {} },
  { id: 'c4', text: 'The Singleton pattern ensures only one instance.', embedding: [1, 0, 0], metadata: {} },
];

async function main() {
  const vectorStore = new VectorStore();
  await vectorStore.addDocument('doc1', chunks);
  vectorStore.setDocumentId('doc1');

  const bm25 = new BM25Service();
  bm25.buildIndex('doc1', chunks);
  bm25.setActiveDocument('doc1');

  const hybrid = new HybridSearchService(vectorStore, bm25);

  console.log('--- Test A: точное слово "Singleton" (alpha=0.7) ---');
  // Эмбеддинг запроса [1,0,0] → векторный найдёт c1 и c4 (score=1).
  // BM25 тоже найдёт c1 и c4. Гибрид должен их объединить.
  const rA = await hybrid.search('Singleton', [1, 0, 0], 3, { alpha: 0.7 });
  for (const r of rA) {
    console.log({
      id: r.chunk.id,
      hybrid: r.hybridScore?.toFixed(3),
      vector: r.vectorScore?.toFixed(3),
      bm25: r.bm25Score?.toFixed(3),
    });
  }

  console.log('\n--- Test B: запрос, где векторный и BM25 расходятся (alpha=0.5) ---');
  // Эмбеддинг [0.9, 0.1, 0] → векторный ближе к c1/c4, но c2 тоже немного.
  // BM25 по слову "Factory" → c2.
  const rB = await hybrid.search('Factory', [0.9, 0.1, 0], 4, { alpha: 0.5 });
  for (const r of rB) {
    console.log({
      id: r.chunk.id,
      hybrid: r.hybridScore?.toFixed(3),
      vector: r.vectorScore?.toFixed(3),
      bm25: r.bm25Score?.toFixed(3),
    });
  }

  console.log('\n--- Test C: fallback — BM25 без индекса (другой документ) ---');
  const bm25Empty = new BM25Service();
  const hybridFallback = new HybridSearchService(vectorStore, bm25Empty);
  const rC = await hybridFallback.search('Singleton', [1, 0, 0], 3, { alpha: 0.7 });
  console.log('returned (pure vector):', rC.map(r => ({ id: r.chunk.id, score: r.score.toFixed(3) })));
  console.log('hybridScore should be undefined:', rC[0]?.hybridScore);
}

main().catch(e => { console.error(e); process.exit(1); });
