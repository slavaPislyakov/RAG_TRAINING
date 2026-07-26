import winston from 'winston';
import path from 'path';
import fs from 'fs';

// Убеждаемся, что директория для логов существует
const logsDir = path.join(process.cwd(), 'logs');
if (!fs.existsSync(logsDir)) {
  fs.mkdirSync(logsDir, { recursive: true });
}

// Очищаем логи при старте — каждая сессия начинается с чистого файла
const CLEAR_LOGS_ON_START = true;
if (CLEAR_LOGS_ON_START) {
  for (const file of ['combined.log', 'error.log']) {
    const filePath = path.join(logsDir, file);
    try {
      fs.writeFileSync(filePath, '');
    } catch {
      // файл может ещё не существовать — это нормально
    }
  }
}

// Единый формат timestamp с миллисекундами для точной хронологии
const timestampFormat = winston.format.timestamp({ format: 'YYYY-MM-DD HH:mm:ss.SSS' });

// Порядок полей в JSON-записи лога (структурированное логирование)
const LOG_FIELD_ORDER = ['timestamp', 'level', 'service', 'type', 'operation', 'message', 'stack'];

// Формат логов для файла: каждая запись — однострочный JSON-объект с фиксированным порядком полей
const fileFormat = winston.format.combine(
  timestampFormat,
  winston.format.errors({ stack: true }),
  winston.format.printf((info) => {
    const ordered: Record<string, unknown> = {};
    for (const key of LOG_FIELD_ORDER) {
      if (info[key] !== undefined) ordered[key] = info[key];
    }
    for (const key of Object.keys(info)) {
      if (!LOG_FIELD_ORDER.includes(key) && key !== 'level') {
        ordered[key] = info[key];
      }
    }
    return JSON.stringify(ordered);
  })
);

// Формат логов для консоли: timestamp первым, затем level, message, meta
const consoleFormat = winston.format.combine(
  timestampFormat,
  winston.format.colorize(),
  winston.format.printf(({ timestamp, level, message, ...meta }) => {
    const metaStr = Object.keys(meta).length ? ` ${JSON.stringify(meta)}` : '';
    return `${timestamp} [${level}]: ${message}${metaStr}`;
  })
);

// Создаём логгер
const logger = winston.createLogger({
  level: process.env.LOG_LEVEL || 'info',
  defaultMeta: { service: 'rag-app' },
  transports: [
    // Все логи в combined.log
    new winston.transports.File({
      filename: path.join(logsDir, 'combined.log'),
      format: fileFormat,
    }),
    // Ошибки в error.log
    new winston.transports.File({
      filename: path.join(logsDir, 'error.log'),
      level: 'error',
      format: fileFormat,
    }),
    // Консольный вывод
    new winston.transports.Console({
      format: consoleFormat,
    }),
  ],
});

// Экспортируем обёртки для удобства
export const log = {
  info: (message: string, meta?: Record<string, unknown>) => 
    logger.info(message, meta),
  
  error: (message: string, meta?: Record<string, unknown>) => 
    logger.error(message, meta),
  
  warn: (message: string, meta?: Record<string, unknown>) => 
    logger.warn(message, meta),
  
  debug: (message: string, meta?: Record<string, unknown>) => 
    logger.debug(message, meta),
  
  // Логирование HTTP запросов
  request: (method: string, path: string, status: number, duration: number) => {
    logger.info('HTTP Request', {
      type: 'request',
      method,
      path,
      status,
      duration: `${duration}ms`,
    });
  },
  
  // Логирование RAG операций
  rag: (operation: string, meta: Record<string, unknown>) => {
    logger.info(`RAG: ${operation}`, { type: 'rag', operation, ...meta });
  },
  
  // Логирование PDF обработки
  pdf: (operation: string, meta: Record<string, unknown>) => {
    logger.info(`PDF: ${operation}`, { type: 'pdf', operation, ...meta });
  },
};

export default logger;
