import { Request, Response, Router } from 'express';
import { BM25Service } from '../services/bm25.service';
import { log } from '../services/logger.service';
import { RAGService } from '../services/rag.service';
import { VectorStore } from '../services/vector-store.service';

const router = Router();

let ragService: RAGService | null = null;

// История чата (последние 10 сообщений)
const chatHistory: Array<{role: 'user' | 'assistant', content: string}> = [];
const MAX_HISTORY = 10;

/**
 * Инициализирует RAG сервис с векторным хранилищем и опциональным BM25-сервисом.
 * Re-ranking управляется через env: RERANKING_ENABLED, RERANK_TOP_N, CANDIDATE_MULTIPLIER.
 * Гибридный поиск управляется через env: HYBRID_SEARCH_ENABLED, SEARCH_ALPHA.
 */
export const initRAGService = (vectorStore: VectorStore, bm25Service?: BM25Service) => {
  const reranking = process.env.RERANKING_ENABLED === 'true';
  const rerankTopN = process.env.RERANK_TOP_N ? Number(process.env.RERANK_TOP_N) : undefined;
  const candidateMultiplier = process.env.CANDIDATE_MULTIPLIER ? Number(process.env.CANDIDATE_MULTIPLIER) : undefined;
  const rerankerModel = process.env.RERANKER_MODEL || undefined;
  const hybridSearch = process.env.HYBRID_SEARCH_ENABLED === 'true';
  const searchAlpha = process.env.SEARCH_ALPHA ? Number(process.env.SEARCH_ALPHA) : undefined;

  ragService = new RAGService(vectorStore, undefined, {
    reranking,
    hybridSearch,
    ...(rerankTopN !== undefined && !Number.isNaN(rerankTopN) ? { rerankTopN } : {}),
    ...(candidateMultiplier !== undefined && !Number.isNaN(candidateMultiplier) ? { candidateMultiplier } : {}),
    ...(rerankerModel ? { rerankerModel } : {}),
    ...(searchAlpha !== undefined && !Number.isNaN(searchAlpha) ? { searchAlpha } : {}),
  }, bm25Service);

  log.info('RAG service initialized', {
    reranking,
    rerankerModel: rerankerModel ?? 'default',
    hybridSearch,
    searchAlpha: searchAlpha ?? 'default',
    bm25Enabled: bm25Service?.isEnabled ?? false,
  });
};

/**
 * Записывает одно SSE-событие в ответ.
 */
function writeSseEvent(res: Response, event: string, data: unknown): void {
  res.write(`event: ${event}\n`);
  res.write(`data: ${JSON.stringify(data)}\n\n`);
}

/**
 * POST /api/chat
 * Генерирует ответ на вопрос пользователя (без стриминга — fallback)
 */
router.post('/chat', async (req: Request, res: Response) => {
  try {
    const { query } = req.body;

    if (!query || typeof query !== 'string') {
      log.warn('Chat request missing query');
      return res.status(400).json({ error: 'Вопрос не указан' });
    }

    if (!ragService) {
      log.warn('Chat request without loaded document');
      return res.status(400).json({ error: 'Документ не загружен. Сначала загрузите файл.' });
    }

    log.rag('chat_request', { query: query.substring(0, 100) });
    
    const response = await ragService.generateAnswer(query, chatHistory);

    // Добавляем вопрос и ответ в историю ПОСЛЕ успешного ответа
    chatHistory.push({ role: 'user', content: query });
    chatHistory.push({ role: 'assistant', content: response.answer });

    // Удаляем старые сообщения если превысили лимит (удаляем парами)
    while (chatHistory.length > MAX_HISTORY) {
      chatHistory.shift();
    }

    log.rag('chat_response', { 
      answerLength: response.answer.length,
      sourcesCount: response.sources.length 
    });

    res.json(response);
  } catch (error) {
    log.error('Error in chat', { error: error instanceof Error ? error.message : String(error) });
    res.status(500).json({ error: 'Ошибка при генерации ответа' });
  }
});

/**
 * POST /api/chat/stream
 * Стримит ответ через SSE: события sources → token → done | error
 */
router.post('/chat/stream', async (req: Request, res: Response) => {
  const { query } = req.body;

  if (!query || typeof query !== 'string') {
    return res.status(400).json({ error: 'Вопрос не указан' });
  }

  if (!ragService) {
    return res.status(400).json({ error: 'Документ не загружен. Сначала загрузите файл.' });
  }

  // SSE-заголовки
  res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
  res.setHeader('Cache-Control', 'no-cache');
  res.setHeader('Connection', 'keep-alive');
  res.setHeader('X-Accel-Buffering', 'no'); // отключаем буферизацию в nginx
  res.flushHeaders?.();

  // AbortController для отмены генерации при обрыве соединения клиентом.
  // ВАЖНО: используем res.on('close'), а не req.on('close') — последний срабатывает
  // сразу после чтения body POST-запроса, что преждевременно отменяло стрим.
  const abortController = new AbortController();
  const onClose = () => abortController.abort();
  res.on('close', onClose);

  log.rag('chat_stream_request', { query: query.substring(0, 100) });

  try {
    let fullAnswer = '';

    const generator = ragService.generateAnswerStream(query, chatHistory, undefined, abortController.signal);

    for await (const event of generator) {
      switch (event.type) {
        case 'sources':
          writeSseEvent(res, 'sources', { sources: event.sources });
          break;
        case 'token':
          fullAnswer += event.text;
          writeSseEvent(res, 'token', { text: event.text });
          break;
        case 'done':
          fullAnswer = event.answer || fullAnswer;
          writeSseEvent(res, 'done', { answer: fullAnswer });
          break;
      }
    }

    // Добавляем в историю только если генерация завершилась успешно (не отменена)
    if (!abortController.signal.aborted && fullAnswer.length > 0) {
      chatHistory.push({ role: 'user', content: query });
      chatHistory.push({ role: 'assistant', content: fullAnswer });
      while (chatHistory.length > MAX_HISTORY) {
        chatHistory.shift();
      }
      log.rag('chat_stream_response', { answerLength: fullAnswer.length });
    }
  } catch (error) {
    log.error('Error in chat stream', { error: error instanceof Error ? error.message : String(error) });
    writeSseEvent(res, 'error', { error: 'Ошибка при генерации ответа' });
  } finally {
    res.off('close', onClose);
    res.end();
  }
});

/**
 * DELETE /api/chat/history
 * Очищает историю чата
 */
router.delete('/chat/history', (req: Request, res: Response) => {
  chatHistory.length = 0;
  log.info('Chat history cleared');
  res.json({ success: true, message: 'История очищена' });
});

export { router as chatRouter };
