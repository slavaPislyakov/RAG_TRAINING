import Perplexity from '@perplexity-ai/perplexity_ai';
import { Chunk, ChunkWithEmbedding } from '../types';

export type EmbeddingModel = 'pplx-embed-v1-4b' | 'pplx-embed-context-v1-4b';

export interface EmbeddingOptions {
  model?: EmbeddingModel;
  dimensions?: number; // Matryoshka dimensions: 256, 512, 1024, 2560 (full)
}

export class EmbeddingService {
  private client: Perplexity;
  private model: EmbeddingModel = 'pplx-embed-context-v1-4b'; // Контекстуализированная модель для лучшего RAG
  private dimensions: number = 512; // Matryoshka: 512 для баланса качество/размер

  constructor(apiKey?: string, options?: EmbeddingOptions) {
    this.client = new Perplexity({
      apiKey: apiKey || process.env.PERPLEXITY_API_KEY
    });
    
    if (options?.model) {
      this.model = options.model;
    }
    if (options?.dimensions) {
      this.dimensions = options.dimensions;
    }
  }

  /**
   * Генерирует стандартные эмбеддинги для списка текстов
   * @param texts Массив текстов для эмбеддинга
   * @returns Массив эмбеддингов
   */
  async generateEmbeddings(texts: string[]): Promise<number[][]> {
    try {
      const response = await this.client.embeddings.create({
        input: texts,
        model: 'pplx-embed-v1-4b',
        encoding_format: 'base64_int8',
        dimensions: this.dimensions
      });

      if (!response.data) {
        throw new Error('No embedding data in response');
      }

      const embeddings: number[][] = response.data.map((item) => {
        const embedding = item.embedding;
        if (!embedding) {
          throw new Error('Embedding is undefined');
        }
        if (typeof embedding === 'string') {
          return this.decodeBase64Embedding(embedding, this.dimensions);
        }
        return this.truncateEmbedding(embedding, this.dimensions);
      });

      return embeddings;
    } catch (error) {
      console.error('Error generating embeddings:', error);
      throw error;
    }
  }

  /**
   * Генерирует эмбеддинги для чанков документа
   * Использует контекстуализированные эмбеддинги для лучшего понимания связей между чанками
   * @param chunks Массив чанков (должны быть в порядке из одного документа)
   * @returns Массив чанков с эмбеддингами
   */
  async embedChunks(
    chunks: Chunk[],
    onProgress?: (current: number, total: number) => void
  ): Promise<ChunkWithEmbedding[]> {
    const MAX_CHARS_PER_BATCH = 8000; // Максимум символов в одном запросе
    const MAX_CHUNKS_PER_BATCH = 10; // Максимум чанков в одном запросе
    const result: ChunkWithEmbedding[] = [];
    const total = chunks.length;
    let processed = 0;
    
    // Разбиваем на батчи с учётом лимитов
    for (let i = 0; i < chunks.length;) {
      const batch: Chunk[] = [];
      let batchChars = 0;
      
      // Собираем батч с учётом лимитов
      while (i < chunks.length && batch.length < MAX_CHUNKS_PER_BATCH) {
        const chunk = chunks[i];
        if (batchChars + chunk.text.length > MAX_CHARS_PER_BATCH && batch.length > 0) {
          break; // Превышен лимит символов
        }
        batch.push(chunk);
        batchChars += chunk.text.length;
        i++;
      }
      
      if (batch.length === 0) {
        i++; // Защита от бесконечного цикла
        continue;
      }
      
      const texts = batch.map(c => c.text);
      
      console.log(`Обработка батча ${Math.floor((i - batch.length) / MAX_CHUNKS_PER_BATCH) + 1} (${batch.length} чанков, ${batchChars} символов)`);
      
      const embeddings = await this.generateEmbeddings(texts);
      
      for (let j = 0; j < batch.length; j++) {
        if (!embeddings[j] || embeddings[j].length === 0) {
          console.error('Пустой эмбеддинг для чанка:', batch[j].id);
          continue;
        }
        result.push({
          ...batch[j],
          embedding: embeddings[j]
        });
      }

      processed += batch.length;
      if (onProgress) {
        onProgress(processed, total);
      }
    }

    return result;
  }

  /**
   * Генерирует эмбеддинг для запроса
   * Использует стандартные эмбеддинги для совместимости с документом
   * @param text Текст запроса
   * @returns Эмбеддинг запроса
   */
  async embedQuery(text: string): Promise<number[]> {
    // Используем стандартные эмбеддинги для совместимости
    const response = await this.client.embeddings.create({
      input: [text],
      model: 'pplx-embed-v1-4b',
      encoding_format: 'base64_int8',
      dimensions: this.dimensions
    });

    const responseData = response.data?.[0];
    if (!responseData || !responseData.embedding) {
      throw new Error('No embedding data in response');
    }

    const embedding = responseData.embedding;
    if (typeof embedding === 'string') {
      return this.decodeBase64Embedding(embedding, this.dimensions);
    }
    return this.truncateEmbedding(embedding, this.dimensions);
  }

  /**
   * Декодирует base64 int8 эмбеддинг в массив чисел с обрезкой до нужной размерности
   * @param base64String Base64-encoded int8 embedding
   * @param dimensions Целевая размерность (Matryoshka)
   */
  private decodeBase64Embedding(base64String: string, dimensions: number): number[] {
    const buffer = Buffer.from(base64String, 'base64');
    const int8Array = new Int8Array(buffer.buffer, buffer.byteOffset, buffer.length);
    // Matryoshka: берем только первые N измерений
    return Array.from(int8Array.slice(0, dimensions)).map(n => n as number);
  }

  /**
   * Обрезает эмбеддинг до нужной размерности (Matryoshka)
   */
  private truncateEmbedding(embedding: number[], dimensions: number): number[] {
    return embedding.slice(0, dimensions);
  }

  /**
   * Устанавливает размерность эмбеддингов (Matryoshka)
   * @param dimensions Новая размерность (256, 512, 1024, 2560)
   */
  setDimensions(dimensions: number): void {
    this.dimensions = dimensions;
  }

  /**
   * Возвращает текущую размерность эмбеддингов
   */
  getDimensions(): number {
    return this.dimensions;
  }
}
