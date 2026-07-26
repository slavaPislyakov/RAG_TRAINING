/**
 * E2E-тест гибридного поиска (BM25 + векторный) + reranking на реальном документе.
 *
 * Загружает сохранённую книгу по паттернам проектирования из storage/, строит
 * VectorStore + BM25Service + HybridSearchService + RerankerService и прогоняет
 * набор запросов через 3 режима:
 *   A) pure vector — текущее поведение по умолчанию (HYBRID_SEARCH_ENABLED=false)
 *   B) hybrid     — BM25 + векторный, alpha=0.7
 *   C) hybrid+rerank — гибрид отдаёт 15 кандидатов, reranker сужает до 5
 *
 * Использует РЕАЛЬНЫЕ эмбеддинги Perplexity (для запросов) и РЕАЛЬНУЮ reranker-модель
 * (onnx-community/bge-reranker-v2-m3-ONNX). LLM не вызывается — проверяется только
 * retrieval-пайплайн (то, что изменили в п.5).
 *
 * Запуск: npx tsx scripts/e2e-hybrid-rerank.ts
 * (нужен .env с PERPLEXITY_API_KEY; первый запуск скачает reranker-модель ~570 МБ)
 */
import dotenv from 'dotenv';
dotenv.config();

import path from 'path';
import { BM25Service } from '../src/services/bm25.service';
import { EmbeddingService } from '../src/services/embedding.service';
import { RerankerService } from '../src/services/reranker.service';
import { HybridSearchService } from '../src/services/search.service';
import { VectorStore } from '../src/services/vector-store.service';
import { ChunkWithEmbedding } from '../src/types';

const STORAGE_PATH = path.join(__dirname, '..', 'storage', 'doc_1784482543581_4l2fe86zl.json');
const TOP_K = 5;
const CANDIDATE_K = 15; // topK * multiplier(3)
const ALPHA = 0.7;

interface ModeResult {
  mode: string;
  results: Array<{ id: string; preview: string; score: number; vectorScore?: number; bm25Score?: number; hybridScore?: number; rerankScore?: number }>;
}

const QUERIES = [
  'что такое паттерн Singleton?',                                    // точное ключевое слово
  'как создать только один экземпляр класса',                         // перефразировка (без слова Singleton)
  'покажи реализацию паттерна Singleton на JavaScript',              // код + точное слово
  'Factory Method для создания объектов',                           // другое точное ключевое слово
];

async function main() {
  console.log('=== E2E: Hybrid Search (BM25 + vector) + Reranking ===\n');

  // 1. Загружаем реальный документ
  console.log(`Loading document: ${STORAGE_PATH}`);
  // eslint-disable-next-line @typescript-eslint/no-var-requires
  const docData = require(STORAGE_PATH) as { documentId: string; chunks: ChunkWithEmbedding[] };
  const documentId = docData.documentId;
  const chunks = docData.chunks;
  console.log(`Loaded: documentId=${documentId}, chunks=${chunks.length}, embedding dims=${chunks[0].embedding.length}\n`);

  // 2. Строим сервисы
  const vectorStore = new VectorStore();
  await vectorStore.addDocument(documentId, chunks);
  vectorStore.setDocumentId(documentId);

  const bm25 = new BM25Service();
  bm25.buildIndex(documentId, chunks);
  bm25.setActiveDocument(documentId);

  const hybrid = new HybridSearchService(vectorStore, bm25);
  const reranker = new RerankerService();
  const embeddingService = new EmbeddingService();

  const allResults: Array<{ query: string; modes: ModeResult[] }> = [];

  for (const query of QUERIES) {
    console.log(`\n${'='.repeat(80)}`);
    console.log(`QUERY: "${query}"`);
    console.log('='.repeat(80));

    // Эмбеддинг запроса (реальный API-вызов)
    const queryEmbedding = await embeddingService.embedQuery(query);

    // --- Mode A: pure vector ---
    const aResults = await vectorStore.search(queryEmbedding, TOP_K);
    const modeA: ModeResult = {
      mode: 'A) pure vector',
      results: aResults.map(r => ({
        id: r.chunk.id,
        preview: preview(r.chunk.text),
        score: r.score,
      })),
    };

    // --- Mode B: hybrid (BM25 + vector), alpha=0.7 ---
    const bResults = await hybrid.search(query, queryEmbedding, TOP_K, { alpha: ALPHA });
    const modeB: ModeResult = {
      mode: 'B) hybrid (alpha=0.7)',
      results: bResults.map(r => ({
        id: r.chunk.id,
        preview: preview(r.chunk.text),
        score: r.score,
        vectorScore: r.vectorScore,
        bm25Score: r.bm25Score,
        hybridScore: r.hybridScore,
      })),
    };

    // --- Mode C: hybrid + rerank (15 кандидатов → 5) ---
    const cCandidates = await hybrid.search(query, queryEmbedding, CANDIDATE_K, { alpha: ALPHA });
    const cReranked = await reranker.rerank(query, cCandidates, TOP_K);
    const modeC: ModeResult = {
      mode: 'C) hybrid + rerank',
      results: cReranked.map(r => ({
        id: r.chunk.id,
        preview: preview(r.chunk.text),
        score: r.score,
        vectorScore: r.vectorScore,
        bm25Score: r.bm25Score,
        hybridScore: r.hybridScore,
        rerankScore: r.rerankScore,
      })),
    };

    // Печать сравнения
    for (const mode of [modeA, modeB, modeC]) {
      console.log(`\n--- ${mode.mode} ---`);
      mode.results.forEach((r, i) => {
        const extra = [
          r.vectorScore !== undefined ? `v=${r.vectorScore.toFixed(3)}` : null,
          r.bm25Score !== undefined ? `b=${r.bm25Score.toFixed(3)}` : null,
          r.hybridScore !== undefined ? `h=${r.hybridScore.toFixed(3)}` : null,
          r.rerankScore !== undefined ? `r=${r.rerankScore.toFixed(3)}` : null,
        ].filter(Boolean).join(' ');
        console.log(`  [${i + 1}] ${r.id} | score=${r.score.toFixed(3)} ${extra ? '| ' + extra : ''}`);
        console.log(`      ${r.preview}`);
      });
    }

    allResults.push({ query, modes: [modeA, modeB, modeC] });
  }

  // Сохраняем JSON для документации
  const outPath = path.join(__dirname, 'e2e-hybrid-rerank-results.json');
  // eslint-disable-next-line @typescript-eslint/no-var-requires
  const fs = require('fs');
  fs.writeFileSync(outPath, JSON.stringify(allResults, null, 2));
  console.log(`\n\nResults saved to: ${outPath}`);
}

function preview(text: string, len = 100): string {
  const clean = text.replace(/\s+/g, ' ').trim();
  return clean.length > len ? clean.substring(0, len) + '…' : clean;
}

main().catch(e => { console.error(e); process.exit(1); });
