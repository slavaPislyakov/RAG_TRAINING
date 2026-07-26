export interface Chunk {
  id: string;
  text: string;
  metadata?: Record<string, unknown>;
}

export interface ChunkWithEmbedding extends Chunk {
  embedding: number[];
}

export interface SearchResult {
  chunk: Chunk;
  score: number;
  /** Оценка cross-encoder'а (0..1) после re-ranking. Заполняется только если reranking включён. */
  rerankScore?: number;
  /** Score векторного поиска (косинусное сходство), если применялся гибридный поиск. */
  vectorScore?: number;
  /** Нормализованный score BM25 (0..1), если применялся гибридный поиск. */
  bm25Score?: number;
  /** Итоговый взвешенный score гибридного поиска. Заполняется только если hybridSearch включён. */
  hybridScore?: number;
}

export interface RAGResponse {
  answer: string;
  sources: Array<{
    text: string;
    score: number;
    /** Оценка cross-encoder'а (0..1), если применялся re-ranking. */
    rerankScore?: number;
    /** Score векторного поиска, если применялся гибридный поиск. */
    vectorScore?: number;
    /** Нормализованный score BM25 (0..1), если применялся гибридный поиск. */
    bm25Score?: number;
    /** Итоговый взвешенный score гибридного поиска. */
    hybridScore?: number;
    metadata?: Record<string, unknown>;
  }>;
}

export interface DocumentMetadata {
  fileName: string;
  fileType: 'txt' | 'pdf';
  fileSize: number;
  uploadedAt: Date;
  title?: string;
  author?: string;
  pageCount?: number;
}

export interface UploadResponse {
  success: boolean;
  message: string;
  chunksCount: number;
  fileName: string;
  fileType: 'txt' | 'pdf';
  metadata?: {
    title?: string;
    author?: string;
    pageCount?: number;
  };
  documentId?: string;
  documents?: StoredDocument[];
  activeDocumentId?: string | null;
}

export interface StoredDocument {
  id: string;
  fileName: string;
  fileType: 'txt' | 'pdf';
  uploadedAt: string;
  chunksCount: number;
  metadata?: {
    title?: string;
    author?: string;
    pageCount?: number;
  };
}

export interface StorageData {
  version: string;
  documents: StoredDocument[];
  activeDocumentId: string | null;
}

export interface VectorStoreData {
  documentId: string;
  chunks: ChunkWithEmbedding[];
  savedAt: string;
}
