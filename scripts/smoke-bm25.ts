import { BM25Service } from '../src/services/bm25.service';
import { ChunkWithEmbedding } from '../src/types';

function makeChunk(id: string, text: string): ChunkWithEmbedding {
  return { id, text, embedding: [], metadata: {} };
}

async function main() {
  const bm25 = new BM25Service();

  const chunks: ChunkWithEmbedding[] = [
    makeChunk('c1', 'Паттерн Singleton гарантирует, что у класса есть только один экземпляр.'),
    makeChunk('c2', 'Factory Method создаёт объекты без указания конкретного класса.'),
    makeChunk('c3', 'Observer позволяет объектам подписываться на изменения состояния.'),
    makeChunk('c4', 'The Singleton pattern ensures a class has only one instance.'),
  ];

  bm25.buildIndex('doc1', chunks);
  bm25.setActiveDocument('doc1');

  console.log('--- Test 1: точное ключевое слово "Singleton" (рус) ---');
  const r1 = await bm25.search('Singleton', 3);
  console.log(r1);

  console.log('\n--- Test 2: точное слово "Factory" ---');
  const r2 = await bm25.search('Factory Method', 3);
  console.log(r2);

  console.log('\n--- Test 3: запрос без совпадений "weather" ---');
  const r3 = await bm25.search('weather news', 3);
  console.log(r3);

  console.log('\n--- Test 4: нет активного документа ---');
  bm25.setActiveDocument(null);
  const r4 = await bm25.search('Singleton', 3);
  console.log(r4);

  console.log('\n--- Test 5: нормализация — все score в [0,1] ---');
  bm25.setActiveDocument('doc1');
  const r5 = await bm25.search('Singleton', 4);
  console.log('min/max:', Math.min(...r5.map(x => x.score)), Math.max(...r5.map(x => x.score)));
}

main().catch(e => { console.error(e); process.exit(1); });
