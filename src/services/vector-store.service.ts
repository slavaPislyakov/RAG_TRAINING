import { ChunkWithEmbedding, SearchResult } from '../types';

/**
 * Векторное хранилище с поддержкой нескольких документов.
 * Чанки хранятся по documentId, поиск может идти по конкретному документу
 * или по всем сразу.
 */
export class VectorStore {
  // documentId -> Map(chunkId -> ChunkWithEmbedding)
  private documents: Map<string, Map<string, ChunkWithEmbedding>> = new Map();
  private activeDocumentId: string | null = null;

  /**
   * Добавляет чанки документа в хранилище.
   * Если документ с таким id уже есть — он заменяется.
   */
  async addDocument(documentId: string, chunks: ChunkWithEmbedding[]): Promise<void> {
    const chunkMap = new Map<string, ChunkWithEmbedding>();
    for (const chunk of chunks) {
      chunkMap.set(chunk.id, chunk);
    }
    this.documents.set(documentId, chunkMap);
  }

  /**
   * Обратная совместимость: добавляет чанки в активный документ
   * (или создаёт новый, если активного нет).
   * @deprecated использовать addDocument(documentId, chunks)
   */
  async addChunks(chunks: ChunkWithEmbedding[]): Promise<void> {
    const documentId = this.activeDocumentId ?? `doc_${Date.now()}_${Math.random().toString(36).slice(2, 11)}`;
    if (!this.activeDocumentId) {
      this.activeDocumentId = documentId;
    }
    await this.addDocument(documentId, chunks);
  }

  /**
   * Загружает данные из сохранённого состояния.
   * Заменяет документ целиком.
   */
  loadFromData(chunks: ChunkWithEmbedding[], documentId?: string): void {
    const id = documentId ?? this.activeDocumentId;
    if (!id) {
      return;
    }
    const chunkMap = new Map<string, ChunkWithEmbedding>();
    for (const chunk of chunks) {
      chunkMap.set(chunk.id, chunk);
    }
    this.documents.set(id, chunkMap);
    this.activeDocumentId = id;
  }

  /**
   * Устанавливает ID активного документа.
   * Документ должен быть добавлен ранее через addDocument/loadFromData.
   */
  setDocumentId(id: string): void {
    this.activeDocumentId = id;
  }

  /**
   * Получает ID активного документа.
   */
  getDocumentId(): string | null {
    return this.activeDocumentId;
  }

  /**
   * Возвращает список ID всех документов в хранилище.
   */
  getDocuments(): string[] {
    return Array.from(this.documents.keys());
  }

  /**
   * Возвращает чанки конкретного документа.
   */
  getDocumentChunks(documentId: string): ChunkWithEmbedding[] {
    const doc = this.documents.get(documentId);
    return doc ? Array.from(doc.values()) : [];
  }

  /**
   * Удаляет документ из хранилища.
   * Если удалили активный — сбрасывает activeDocumentId.
   */
  removeDocument(documentId: string): boolean {
    const deleted = this.documents.delete(documentId);
    if (deleted && this.activeDocumentId === documentId) {
      this.activeDocumentId = null;
    }
    return deleted;
  }

  /**
   * Очищает всё хранилище (все документы).
   */
  clear(): void {
    this.documents.clear();
    this.activeDocumentId = null;
  }

  /**
   * Очищает только активный документ (оставляет остальные).
   */
  clearActive(): void {
    if (this.activeDocumentId) {
      this.documents.delete(this.activeDocumentId);
      this.activeDocumentId = null;
    }
  }

  /**
   * Получает все чанки активного документа.
   * Если активного документа нет — возвращает пустой массив.
   */
  getAllChunks(): ChunkWithEmbedding[] {
    if (!this.activeDocumentId) {
      return [];
    }
    return this.getDocumentChunks(this.activeDocumentId);
  }

  /**
   * Проверяет, есть ли данные в активном документе.
   */
  hasData(): boolean {
    if (!this.activeDocumentId) {
      return false;
    }
    const doc = this.documents.get(this.activeDocumentId);
    return doc !== undefined && doc.size > 0;
  }

  /**
   * Получает количество чанков в активном документе.
   */
  getChunksCount(): number {
    return this.getAllChunks().length;
  }

  /**
   * Вычисляет косинусное сходство между двумя векторами.
   */
  private cosineSimilarity(a: number[], b: number[]): number {
    if (a.length !== b.length) {
      throw new Error('Vectors must have the same length');
    }

    let dotProduct = 0;
    let normA = 0;
    let normB = 0;

    for (let i = 0; i < a.length; i++) {
      dotProduct += a[i] * b[i];
      normA += a[i] * a[i];
      normB += b[i] * b[i];
    }

    if (normA === 0 || normB === 0) {
      return 0;
    }

    return dotProduct / (Math.sqrt(normA) * Math.sqrt(normB));
  }

  /**
   * Находит топ-k наиболее похожих чанков для запроса.
   * @param queryEmbedding Эмбеддинг запроса
   * @param topK Количество результатов (по умолчанию 5)
   * @param documentId Если указан — поиск только по этому документу,
   *                  иначе по активному документу
   * @returns Массив результатов поиска с оценками сходства
   */
  async search(queryEmbedding: number[], topK: number = 5, documentId?: string): Promise<SearchResult[]> {
    const targetDocId = documentId ?? this.activeDocumentId;
    if (!targetDocId) {
      return [];
    }

    const doc = this.documents.get(targetDocId);
    if (!doc) {
      return [];
    }

    const similarities: Array<{ id: string; score: number }> = [];

    for (const [id, chunk] of doc) {
      const score = this.cosineSimilarity(queryEmbedding, chunk.embedding);
      similarities.push({ id, score });
    }

    similarities.sort((a, b) => b.score - a.score);

    const topResults = similarities.slice(0, topK);

    return topResults.map(result => ({
      chunk: doc.get(result.id)!,
      score: result.score
    }));
  }
}
