import { Request, Response, Router } from 'express';
import multer from 'multer';
import { BM25Service } from '../services/bm25.service';
import { ChunkingService } from '../services/chunking.service';
import { EmbeddingService } from '../services/embedding.service';
import { log } from '../services/logger.service';
import { PDFService } from '../services/pdf.service';
import { StorageService } from '../services/storage.service';
import { VectorStore } from '../services/vector-store.service';
import { UploadResponse } from '../types';

const router = Router();

// Ленивая инициализация сервисов
const chunkingService = new ChunkingService();
const pdfService = new PDFService();
const storageService = new StorageService();
let embeddingService: EmbeddingService | null = null;
let vectorStore: VectorStore | null = null;
let bm25Service: BM25Service | null = null;

function getEmbeddingService(): EmbeddingService {
  if (!embeddingService) {
    embeddingService = new EmbeddingService();
  }
  return embeddingService;
}

// Разрешённые типы файлов
const ALLOWED_EXTENSIONS = ['.txt', '.pdf'];
const MAX_FILE_SIZE = 50 * 1024 * 1024; // 50 MB

// Настройка multer с ограничениями
const upload = multer({ 
  storage: multer.memoryStorage(),
  limits: {
    fileSize: MAX_FILE_SIZE
  },
  fileFilter: (req, file, callback) => {
    const ext = file.originalname.toLowerCase().slice(file.originalname.lastIndexOf('.'));
    if (ALLOWED_EXTENSIONS.includes(ext)) {
      callback(null, true);
    } else {
      callback(new Error(`Неподдерживаемый тип файла. Разрешены: ${ALLOWED_EXTENSIONS.join(', ')}`));
    }
  }
});

// Глобальный обработчик для отправки прогресса
/**
 * Расширенный payload прогресса: позволяет UI отображать список этапов
 * с их статусами и детальную информацию (например, «12/45»).
 */
export interface ProgressEvent {
  percent: number;
  message: string;
  stage?: string;
  status?: 'pending' | 'active' | 'done';
  detail?: string;
}

let progressEventCallback: ((event: ProgressEvent) => void) | null = null;

export const setProgressEventCallback = (callback: (event: ProgressEvent) => void) => {
  progressEventCallback = callback;
};

const emitProgress = (event: ProgressEvent) => {
  if (progressEventCallback) {
    progressEventCallback(event);
  }
};

/**
 * Список этапов загрузки с диапазонами процентов.
 * Порядок важен — UI рендерит их по этому списку.
 */
const STAGES = [
  { id: 'analyze', label: 'Анализ файла', min: 0, max: 10 },
  { id: 'extract', label: 'Извлечение текста', min: 10, max: 40 },
  { id: 'embeddings', label: 'Генерация эмбеддингов', min: 50, max: 80 },
  { id: 'save', label: 'Сохранение в хранилище', min: 80, max: 95 },
  { id: 'finalize', label: 'Финализация', min: 95, max: 100 },
] as const;

const setStage = (id: string, status: 'pending' | 'active' | 'done', detail?: string) => {
  const stage = STAGES.find(s => s.id === id);
  if (!stage) return;
  const percent = status === 'done' ? stage.max : stage.min;
  emitProgress({
    percent,
    message: stage.label,
    stage: id,
    status,
    detail
  });
};

/**
 * GET /api/progress
 * SSE endpoint для отслеживания прогресса загрузки
 */
router.get('/progress', (req: Request, res: Response) => {
  res.setHeader('Content-Type', 'text/event-stream');
  res.setHeader('Cache-Control', 'no-cache');
  res.setHeader('Connection', 'keep-alive');
  res.flushHeaders();

  let closed = false;
  let finished = false;

  const callback = (event: ProgressEvent) => {
    if (closed || finished) return;
    if (res.writableEnded) return;
    res.write(`data: ${JSON.stringify(event)}\n\n`);
    if (event.percent >= 100) {
      finished = true;
      res.end();
    }
  };

  setProgressEventCallback(callback);

  req.on('close', () => {
    closed = true;
    progressEventCallback = null;
  });
});

/**
 * POST /api/upload
 * Загружает текстовый или PDF файл и создает векторное хранилище
 */
router.post('/upload', upload.single('file'), async (req: Request, res: Response) => {
  try {
    if (!req.file) {
      log.warn('Upload request without file');
      return res.status(400).json({ error: 'Файл не загружен' });
    }

    const fileName = req.file.originalname;
    const fileExt = fileName.toLowerCase().slice(fileName.lastIndexOf('.'));
    
    log.info('File upload started', { fileName, fileExt, size: req.file.size });
    
    let chunks;
    let metadata: UploadResponse['metadata'] = {};

    setStage('analyze', 'active');

    if (fileExt === '.pdf') {
      // Обработка PDF файла
      log.pdf('extraction_started', { fileName });
      setStage('extract', 'active', 'Извлечение текста из PDF...');
      
      const pdfResult = await pdfService.extractChunks(req.file.buffer, 1200, 300);
      setStage('extract', 'active', 'Обработка структуры документа...');
      chunks = pdfResult.chunks;
      
      // Добавляем метаданные PDF к каждому чанку
      chunks = chunks.map(chunk => ({
        ...chunk,
        metadata: {
          ...chunk.metadata,
          source: 'pdf',
          fileName
        }
      }));
      
      metadata = {
        title: pdfResult.metadata.title,
        author: pdfResult.metadata.author,
        pageCount: pdfResult.metadata.pageCount
      };
      
      log.pdf('extraction_completed', { 
        chunksCount: chunks.length, 
        pageCount: pdfResult.metadata.pageCount,
        title: pdfResult.metadata.title 
      });
      setStage('extract', 'done', `${chunks.length} фрагментов`);
    } else if (fileExt === '.txt') {
      // Обработка текстового файла
      log.info('Processing TXT file', { fileName });
      setStage('extract', 'active', 'Чтение текстового файла...');
      
      const text = req.file.buffer.toString('utf-8');

      if (text.trim().length === 0) {
        log.warn('Empty TXT file uploaded', { fileName });
        return res.status(400).json({ error: 'Файл пуст' });
      }

      setStage('extract', 'active', 'Разбиение на фрагменты...');
      chunks = chunkingService.chunkMixedContent(text, 1200, 300);
      
      // Добавляем метаданные TXT к каждому чанку
      chunks = chunks.map(chunk => ({
        ...chunk,
        metadata: {
          ...chunk.metadata,
          source: 'txt',
          fileName
        }
      }));
      
      log.info('TXT processing completed', { chunksCount: chunks.length });
      setStage('extract', 'done', `${chunks.length} фрагментов`);
    } else {
      log.warn('Unsupported file type', { fileExt });
      return res.status(400).json({ 
        error: `Неподдерживаемый тип файла: ${fileExt}. Разрешены: ${ALLOWED_EXTENSIONS.join(', ')}` 
      });
    }

    if (chunks.length === 0) {
      log.warn('No chunks extracted from file', { fileName });
      return res.status(400).json({ error: 'Не удалось извлечь текст из файла' });
    }

    // Используем общее векторное хранилище (поддержка нескольких документов)
    if (!vectorStore) {
      log.error('VectorStore not initialized');
      return res.status(500).json({ error: 'Векторное хранилище не инициализировано' });
    }

    // Генерируем эмбеддинги для чанков с детальным прогрессом
    setStage('analyze', 'done');
    setStage('embeddings', 'active', `0/${chunks.length}`);
    log.rag('embedding_generation_started', { chunksCount: chunks.length });
    const chunksWithEmbeddings = await getEmbeddingService().embedChunks(chunks, (current, total) => {
      const stage = STAGES.find(s => s.id === 'embeddings')!;
      const percent = Math.round(stage.min + (stage.max - stage.min) * (current / total));
      emitProgress({
        percent,
        message: stage.label,
        stage: 'embeddings',
        status: 'active',
        detail: `${current}/${total}`
      });
    });
    setStage('embeddings', 'done', `${chunks.length}/${chunks.length}`);
    setStage('save', 'active', 'Сохранение в хранилище...');
    log.rag('embedding_generation_completed', { 
      dimensions: getEmbeddingService().getDimensions() 
    });

    // Сохраняем в персистентное хранилище (получаем documentId)
    const documentId = await storageService.saveVectorStore(
      chunksWithEmbeddings,
      fileName,
      fileExt === '.pdf' ? 'pdf' : 'txt',
      metadata
    );

    // Добавляем документ в in-memory векторное хранилище и делаем активным
    await vectorStore!.addDocument(documentId, chunksWithEmbeddings);
    vectorStore!.setDocumentId(documentId);
    // Строим BM25-индекс для нового документа и делаем его активным
    bm25Service?.buildIndex(documentId, chunksWithEmbeddings);
    bm25Service?.setActiveDocument(documentId);
    setStage('save', 'done');
    setStage('finalize', 'active');
    log.rag('vector_store_updated', { 
      documentId,
      totalChunks: vectorStore!.getChunksCount(),
      totalDocuments: vectorStore!.getDocuments().length
    });

    log.info('Document saved to storage', { documentId, fileName });

    // Возвращаем список всех документов для обновления UI
    const documents = await storageService.listDocuments();

    const response: UploadResponse = {
      success: true,
      message: 'Файл успешно загружен и обработан',
      chunksCount: chunks.length,
      fileName,
      fileType: fileExt === '.pdf' ? 'pdf' : 'txt',
      metadata: Object.keys(metadata).length > 0 ? metadata : undefined,
      documentId,
      documents,
      activeDocumentId: documentId
    };

    setStage('finalize', 'done', 'Готово!');
    log.info('File upload completed', { fileName, chunksCount: chunks.length });
    res.json(response);
  } catch (error) {
    log.error('Error uploading file', { 
      error: error instanceof Error ? error.message : String(error) 
    });
    const errorMessage = error instanceof Error ? error.message : 'Ошибка при обработке файла';
    res.status(500).json({ error: errorMessage });
  }
});

/**
 * GET /api/status
 * Проверяет, загружен ли документ, и возвращает список всех документов
 */
router.get('/status', async (req: Request, res: Response) => {
  const documents = await storageService.listDocuments();
  const activeDocumentId = vectorStore?.getDocumentId() || null;
  const activeDoc = activeDocumentId
    ? documents.find(d => d.id === activeDocumentId)
    : undefined;
  
  res.json({
    hasDocument: vectorStore?.hasData() || false,
    chunksCount: vectorStore?.getChunksCount() || 0,
    documentId: activeDocumentId,
    fileName: activeDoc?.fileName || null,
    documents,
    activeDocumentId
  });
});

/**
 * GET /api/storage/documents
 * Получает список сохранённых документов
 */
router.get('/storage/documents', async (req: Request, res: Response) => {
  try {
    const documents = await storageService.listDocuments();
    res.json({ documents });
  } catch (error) {
    log.error('Failed to list documents', { error: error instanceof Error ? error.message : String(error) });
    res.status(500).json({ error: 'Ошибка при получении списка документов' });
  }
});

/**
 * POST /api/storage/load/:documentId
 * Загружает документ из хранилища и делает его активным
 */
router.post('/storage/load/:documentId', async (req: Request, res: Response) => {
  try {
    const { documentId } = req.params;
    
    const vectorData = await storageService.loadVectorStore(documentId as string);
    if (!vectorData) {
      return res.status(404).json({ error: 'Документ не найден' });
    }

    if (!vectorStore) {
      return res.status(500).json({ error: 'Векторное хранилище не инициализировано' });
    }

    // Если документ уже в памяти — просто переключаем активный, иначе загружаем
    if (!vectorStore.getDocuments().includes(documentId as string)) {
      vectorStore.loadFromData(vectorData.chunks, documentId as string);
    }
    vectorStore.setDocumentId(documentId as string);
    // Строим BM25-индекс, если его ещё нет для этого документа
    if (bm25Service && !bm25Service.hasIndex(documentId as string)) {
      bm25Service.buildIndex(documentId as string, vectorData.chunks);
    }
    bm25Service?.setActiveDocument(documentId as string);
    await storageService.setActiveDocument(documentId as string);

    log.info('Document loaded from storage', { documentId });
    res.json({ 
      success: true, 
      message: 'Документ загружен',
      chunksCount: vectorData.chunks.length,
      activeDocumentId: documentId
    });
  } catch (error) {
    log.error('Failed to load document', { error: error instanceof Error ? error.message : String(error) });
    res.status(500).json({ error: 'Ошибка при загрузке документа' });
  }
});

/**
 * DELETE /api/storage/documents/:documentId
 * Удаляет документ из хранилища
 */
router.delete('/storage/documents/:documentId', async (req: Request, res: Response) => {
  try {
    const { documentId } = req.params;
    
    const deleted = await storageService.deleteDocument(documentId as string);
    if (!deleted) {
      return res.status(404).json({ error: 'Документ не найден' });
    }

    // Удаляем из in-memory хранилища (если был загружен)
    vectorStore?.removeDocument(documentId as string);
    bm25Service?.removeDocument(documentId as string);

    // Если удалили активный документ, переключаемся на первый доступный
    const documents = await storageService.listDocuments();
    if (documents.length > 0) {
      const newActiveId = documents[0].id;
      // Подгружаем новый активный документ в память, если его там нет
      if (vectorStore && !vectorStore.getDocuments().includes(newActiveId)) {
        const vectorData = await storageService.loadVectorStore(newActiveId);
        if (vectorData) {
          vectorStore.loadFromData(vectorData.chunks, newActiveId);
          // И строим BM25-индекс для него, если ещё не построен
          if (bm25Service && !bm25Service.hasIndex(newActiveId)) {
            bm25Service.buildIndex(newActiveId, vectorData.chunks);
          }
        }
      }
      vectorStore?.setDocumentId(newActiveId);
      bm25Service?.setActiveDocument(newActiveId);
    }

    log.info('Document deleted', { documentId });
    res.json({ 
      success: true, 
      message: 'Документ удалён',
      documents,
      activeDocumentId: vectorStore?.getDocumentId() || null
    });
  } catch (error) {
    log.error('Failed to delete document', { error: error instanceof Error ? error.message : String(error) });
    res.status(500).json({ error: 'Ошибка при удалении документа' });
  }
});

/**
 * DELETE /api/storage/clear
 * Очищает всё хранилище
 */
router.delete('/storage/clear', async (req: Request, res: Response) => {
  try {
    await storageService.clear();
    vectorStore?.clear();
    bm25Service?.clear();
    log.info('Storage cleared');
    res.json({ success: true, message: 'Хранилище очищено' });
  } catch (error) {
    log.error('Failed to clear storage', { error: error instanceof Error ? error.message : String(error) });
    res.status(500).json({ error: 'Ошибка при очистке хранилища' });
  }
});

export { router as uploadRouter, vectorStore };
export const setVectorStore = (store: VectorStore) => {
  vectorStore = store;
};
export const setBm25Service = (service: BM25Service) => {
  bm25Service = service;
};
