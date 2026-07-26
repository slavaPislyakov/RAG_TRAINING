// Загружаем переменные окружения ПЕРЕД всеми импортами
import dotenv from 'dotenv';
dotenv.config();

import express from 'express';
import path from 'path';
import { chatRouter, initRAGService } from './routes/chat.route';
import { setBm25Service, setVectorStore, uploadRouter } from './routes/upload.route';
import { BM25Service } from './services/bm25.service';
import { log } from './services/logger.service';
import { StorageService } from './services/storage.service';
import { VectorStore } from './services/vector-store.service';

const app = express();
const PORT = process.env.PORT || 3000;

// Middleware для логирования запросов
app.use((req, res, next) => {
  const start = Date.now();
  res.on('finish', () => {
    const duration = Date.now() - start;
    log.request(req.method, req.path, res.statusCode, duration);
  });
  next();
});

// Middleware
app.use(express.json());
app.use(express.static(path.join(__dirname, '../public')));

// Инициализируем общее векторное хранилище и BM25-сервис
const vectorStore = new VectorStore();
const bm25Service = new BM25Service();
const storageService = new StorageService();
setVectorStore(vectorStore);
setBm25Service(bm25Service);
initRAGService(vectorStore, bm25Service);

// Routes
app.use('/api', uploadRouter);
app.use('/api', chatRouter);

// Health check
app.get('/health', (req, res) => {
  res.json({ status: 'ok', timestamp: new Date().toISOString() });
});

// Функция автозагрузки сохранённых данных
async function loadSavedData() {
  try {
    await storageService.init();
    const index = await storageService.loadIndex();
    
    // Загружаем все сохранённые документы в память
    for (const doc of index.documents) {
      const vectorData = await storageService.loadVectorStore(doc.id);
      if (vectorData && vectorData.chunks.length > 0) {
        vectorStore.loadFromData(vectorData.chunks, doc.id);
        // Строим BM25-индекс для каждого загруженного документа
        bm25Service.buildIndex(doc.id, vectorData.chunks);
      }
    }

    // Устанавливаем активный документ
    if (index.activeDocumentId && vectorStore.getDocuments().includes(index.activeDocumentId)) {
      vectorStore.setDocumentId(index.activeDocumentId);
      bm25Service.setActiveDocument(index.activeDocumentId);
      log.info('Loaded saved documents from storage', { 
        activeDocumentId: index.activeDocumentId,
        totalDocuments: index.documents.length,
        activeChunksCount: vectorStore.getChunksCount()
      });
    } else if (index.documents.length > 0) {
      vectorStore.setDocumentId(index.documents[0].id);
      bm25Service.setActiveDocument(index.documents[0].id);
      log.info('Active document not found, using first available', {
        activeDocumentId: index.documents[0].id,
        totalDocuments: index.documents.length
      });
    }
  } catch (error) {
    log.error('Failed to load saved data', { error: error instanceof Error ? error.message : String(error) });
  }
}

// Запуск сервера
async function startServer() {
  await loadSavedData();
  
  app.listen(PORT, () => {
    log.info('Server started', { port: PORT, url: `http://localhost:${PORT}` });
  });
}

startServer();

export default app;
