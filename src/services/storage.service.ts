import fs from 'fs/promises';
import path from 'path';
import { log } from './logger.service';
import { StoredDocument, StorageData, VectorStoreData, ChunkWithEmbedding } from '../types';

const STORAGE_VERSION = '1.0.0';
const STORAGE_DIR = path.join(process.cwd(), 'storage');
const INDEX_FILE = path.join(STORAGE_DIR, 'index.json');

export class StorageService {
  private initialized = false;

  /**
   * Инициализирует директорию для хранения
   */
  async init(): Promise<void> {
    try {
      await fs.mkdir(STORAGE_DIR, { recursive: true });
      
      // Создаём индекс если не существует
      try {
        await fs.access(INDEX_FILE);
      } catch {
        await this.saveIndex({
          version: STORAGE_VERSION,
          documents: [],
          activeDocumentId: null
        });
      }
      
      this.initialized = true;
      log.info('Storage initialized', { storageDir: STORAGE_DIR });
    } catch (error) {
      log.error('Failed to initialize storage', { error: error instanceof Error ? error.message : String(error) });
      throw error;
    }
  }

  /**
   * Загружает индекс документов
   */
  async loadIndex(): Promise<StorageData> {
    if (!this.initialized) await this.init();
    
    try {
      const data = await fs.readFile(INDEX_FILE, 'utf-8');
      return JSON.parse(data);
    } catch (error) {
      log.error('Failed to load index', { error: error instanceof Error ? error.message : String(error) });
      return {
        version: STORAGE_VERSION,
        documents: [],
        activeDocumentId: null
      };
    }
  }

  /**
   * Сохраняет индекс документов
   */
  async saveIndex(index: StorageData): Promise<void> {
    await fs.writeFile(INDEX_FILE, JSON.stringify(index, null, 2), 'utf-8');
    log.info('Index saved', { documentsCount: index.documents.length });
  }

  /**
   * Генерирует уникальный ID документа
   */
  private generateId(): string {
    return `doc_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`;
  }

  /**
   * Сохраняет векторное хранилище для документа
   */
  async saveVectorStore(
    chunks: ChunkWithEmbedding[],
    fileName: string,
    fileType: 'txt' | 'pdf',
    metadata?: { title?: string; author?: string; pageCount?: number }
  ): Promise<string> {
    if (!this.initialized) await this.init();

    const documentId = this.generateId();
    const vectorFile = path.join(STORAGE_DIR, `${documentId}.json`);

    // Сохраняем векторные данные
    const vectorData: VectorStoreData = {
      documentId,
      chunks,
      savedAt: new Date().toISOString()
    };
    await fs.writeFile(vectorFile, JSON.stringify(vectorData), 'utf-8');

    // Обновляем индекс
    const index = await this.loadIndex();
    const storedDoc: StoredDocument = {
      id: documentId,
      fileName,
      fileType,
      uploadedAt: new Date().toISOString(),
      chunksCount: chunks.length,
      metadata
    };
    
    index.documents.push(storedDoc);
    index.activeDocumentId = documentId;
    await this.saveIndex(index);

    log.info('Vector store saved', { documentId, fileName, chunksCount: chunks.length });
    return documentId;
  }

  /**
   * Загружает векторное хранилище по ID документа
   */
  async loadVectorStore(documentId: string): Promise<VectorStoreData | null> {
    if (!this.initialized) await this.init();

    const vectorFile = path.join(STORAGE_DIR, `${documentId}.json`);
    
    try {
      const data = await fs.readFile(vectorFile, 'utf-8');
      return JSON.parse(data);
    } catch (error) {
      log.error('Failed to load vector store', { documentId, error: error instanceof Error ? error.message : String(error) });
      return null;
    }
  }

  /**
   * Загружает активный документ
   */
  async loadActiveDocument(): Promise<VectorStoreData | null> {
    const index = await this.loadIndex();
    
    if (!index.activeDocumentId) {
      return null;
    }

    return this.loadVectorStore(index.activeDocumentId);
  }

  /**
   * Устанавливает активный документ
   */
  async setActiveDocument(documentId: string): Promise<boolean> {
    const index = await this.loadIndex();
    
    const doc = index.documents.find(d => d.id === documentId);
    if (!doc) {
      log.warn('Document not found', { documentId });
      return false;
    }

    index.activeDocumentId = documentId;
    await this.saveIndex(index);
    log.info('Active document set', { documentId, fileName: doc.fileName });
    return true;
  }

  /**
   * Удаляет документ
   */
  async deleteDocument(documentId: string): Promise<boolean> {
    const index = await this.loadIndex();
    
    const docIndex = index.documents.findIndex(d => d.id === documentId);
    if (docIndex === -1) {
      return false;
    }

    // Удаляем файл с векторами
    const vectorFile = path.join(STORAGE_DIR, `${documentId}.json`);
    try {
      await fs.unlink(vectorFile);
    } catch (error) {
      // Игнорируем ошибку если файл не существует
    }

    // Удаляем из индекса
    index.documents.splice(docIndex, 1);
    
    // Если удалили активный документ, сбрасываем
    if (index.activeDocumentId === documentId) {
      index.activeDocumentId = index.documents.length > 0 ? index.documents[0].id : null;
    }
    
    await this.saveIndex(index);
    log.info('Document deleted', { documentId });
    return true;
  }

  /**
   * Получает список документов
   */
  async listDocuments(): Promise<StoredDocument[]> {
    const index = await this.loadIndex();
    return index.documents;
  }

  /**
   * Очищает всё хранилище
   */
  async clear(): Promise<void> {
    const index = await this.loadIndex();
    
    for (const doc of index.documents) {
      const vectorFile = path.join(STORAGE_DIR, `${doc.id}.json`);
      try {
        await fs.unlink(vectorFile);
      } catch {
        // Игнорируем ошибки
      }
    }

    await this.saveIndex({
      version: STORAGE_VERSION,
      documents: [],
      activeDocumentId: null
    });
    
    log.info('Storage cleared');
  }
}
