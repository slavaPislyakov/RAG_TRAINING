# RAG Приложение с Perplexity API

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Node](https://img.shields.io/badge/node-%3E%3D20-green.svg)
![TypeScript](https://img.shields.io/badge/typescript-5.7-blue.svg)
![Express](https://img.shields.io/badge/express-4.21-black.svg)
![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)

> Приложение для ответов на вопросы по загруженному документу с использованием
> RAG (Retrieval-Augmented Generation) и Perplexity API.
> Ответы строятся **только** на содержимом документа — если информации нет,
> система честно об этом сообщает.

---

## Содержание

- [Особенности](#особенности)
- [Технологии](#технологии)
- [Модели Perplexity](#модели-perplexity)
- [Архитектура](#архитектура)
- [Быстрый старт](#быстрый-старт)
- [Установка](#установка)
- [Конфигурация](#конфигурация)
- [Запуск](#запуск)
- [Docker](#docker)
- [API Endpoints](#api-endpoints)
- [Логирование](#логирование)
- [Тестирование](#тестирование)
- [Как это работает](#как-это-работает)
- [Ограничения](#ограничения)
- [Roadmap](#roadmap)
- [FAQ](#faq)
- [Contributing](#contributing)
- [Лицензия](#лицензия)
- [Благодарности](#благодарности)

## Особенности

- 📄 Загрузка текстовых файлов (`.txt`) и PDF (`.pdf`) до 50 MB
- 📊 Поддержка сложной структуры PDF: таблицы, сноски, заголовки, списки
- 🔍 Семантический поиск с эмбеддингами Perplexity
- 🧠 **Re-ranking** через cross-encoder (`bge-reranker-v2-m3`, опционально)
- ⚖️ **Гибридный поиск** BM25 + векторный (опционально)
- 💬 Ответы **только** на основе содержимого документа
- 🚫 Если информации нет в документе — система честно сообщает об этом
- 🎯 Минимальные галлюцинации благодаря `temperature=0` и `sonar-pro`
- ⚡ Matryoshka Dimensions (512) — баланс качества и размера
- 🗂️ **Мультидокументность**: загрузка нескольких документов и переключение между ними
- 💾 **Персистентное хранилище**: эмбеддинги сохраняются между перезапусками
- 📡 **SSE-стриминг** ответа с отменой генерации через `AbortController`
- 📈 **SSE-прогресс** загрузки и обработки файла
- 📝 Структурированное логирование в файлы (Winston)
- 🐳 Готов к запуску в Docker

## Технологии

| Категория | Технология |
|-----------|-----------|
| Язык | TypeScript 5.7, Node.js 20+ |
| Сервер | Express 4 |
| LLM | Perplexity Chat Completions (`sonar-pro`) |
| Эмбеддинги | Perplexity Embeddings (`pplx-embed-v1-0.6b`) |
| Векторное хранилище | In-memory + файловое (Matryoshka 512) |
| PDF | `pdfjs-dist` (извлечение структуры) |
| Загрузка файлов | `multer` (memory storage) |
| Re-ranking | `@huggingface/transformers` (ONNX cross-encoder) |
| BM25 | `wink-bm25-text-search` |
| Логирование | `winston` |
| Запуск | `tsx` (dev), `tsc` + `node` (prod) |

## Модели Perplexity

### Эмбеддинги: `pplx-embed-v1-0.6b`

Используется для преобразования текста в векторы для семантического поиска.

| Характеристика | Значение |
|----------------|----------|
| Размер модели | 0.6B параметров |
| Размерность | 1024 (full) / 512 (Matryoshka) |
| Цена | $0.0001 / 1M токенов |
| Преимущество | Быстрые, дешёвые, хорошее качество |

**Альтернативы:**
- `pplx-embed-v1-4b` — более мощная модель (2560 измерений), лучше для сложных документов

### Генерация: `sonar-pro`

Используется для генерации ответов на основе найденного контекста.

| Характеристика | Значение |
|----------------|----------|
| Назначение | RAG, анализ контекста |
| Max tokens | 2048 |
| Преимущество | Лучше следует инструкциям, меньше галлюцинаций |

**Альтернативы:**
- `sonar` — быстрее и дешевле, но хуже понимает сложный контекст
- `sonar-reasoning-pro` — для задач, требующих логических рассуждений

### Matryoshka Dimensions

Техника усечения эмбеддингов без потери качества.

| Размерность | Хранение | Качество | Применение |
|-------------|----------|----------|------------|
| 1024 (full) | 1 KB | Максимальная | Точные задачи |
| **512** | 512 B | Высокая | **RAG (по умолчанию)** |
| 256 | 256 B | Средняя | Быстрый поиск |

**Где посмотреть модели:**
- [Perplexity Docs — Embeddings](https://docs.perplexity.ai/docs/embeddings)
- [Perplexity Docs — Chat Completions](https://docs.perplexity.ai/docs/chat-completions-api)
- [Perplexity Console](https://console.perplexity.ai)

## Архитектура

```
rag-app/
├── src/
│   ├── services/
│   │   ├── chunking.service.ts     # Разбиение текста на чанки
│   │   ├── embedding.service.ts    # Генерация эмбеддингов
│   │   ├── vector-store.service.ts # Векторное хранилище (in-memory)
│   │   ├── search.service.ts       # Гибридный поиск (BM25 + vector)
│   │   ├── bm25.service.ts          # BM25-индекс
│   │   ├── reranker.service.ts      # Cross-encoder re-ranking
│   │   ├── rag.service.ts           # RAG логика (поиск + генерация)
│   │   ├── pdf.service.ts           # PDF обработка
│   │   ├── storage.service.ts       # Персистентное хранилище
│   │   └── logger.service.ts        # Логирование (Winston)
│   ├── routes/
│   │   ├── upload.route.ts          # Загрузка, прогресс, storage API
│   │   └── chat.route.ts            # Чат API (включая SSE-стрим)
│   ├── types/
│   │   ├── index.ts                 # TypeScript типы
│   │   └── wink-bm25-text-search.d.ts
│   └── index.ts                     # Точка входа Express
├── public/
│   ├── index.html                   # Веб-интерфейс
│   └── styles.css
├── scripts/
│   ├── smoke-bm25.ts                # Smoke-тест BM25
│   ├── smoke-hybrid.ts              # Smoke-тест гибридного поиска
│   ├── e2e-hybrid-rerank.ts         # E2E гибрид + rerank
│   └── e2e-hybrid-rerank-results.json
├── storage/                          # Сохранённые эмбеддинги (gitignored)
├── logs/                             # Логи (создаются автоматически)
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── tsconfig.json
└── package.json
```

## Быстрый старт

```bash
# 1. Клонировать и установить
git clone <repository-url>
cd rag-app
npm install

# 2. Настроить окружение
cp .env.example .env
# откройте .env и впишите PERPLEXITY_API_KEY=...

# 3. Запустить в dev-режиме
npm run dev

# 4. Открыть http://localhost:3000 и загрузить .txt или .pdf
```

## Установка

### Требования

- **Node.js** 20+
- **npm** (или `yarn` / `pnpm`)
- **API ключ Perplexity** — получить на <https://console.perplexity.ai>

### Шаги установки

1. Клонируйте репозиторий:

```bash
git clone <repository-url>
cd rag-app
```

2. Установите зависимости:

```bash
npm install
```

3. Создайте файл `.env` из шаблона:

```bash
cp .env.example .env
```

4. Получите API ключ Perplexity:
   - Зарегистрируйтесь на <https://console.perplexity.ai>
   - Создайте API ключ
   - Добавьте ключ в файл `.env`:

     ```env
     PERPLEXITY_API_KEY=your_actual_api_key_here
     ```

5. (Опционально) Включите re-ranking и/или гибридный поиск —
   см. раздел [Конфигурация](#конфигурация).

## Конфигурация

### Переменные окружения

| Переменная | Описание | По умолчанию |
|------------|----------|---------------|
| `PERPLEXITY_API_KEY` | API ключ Perplexity (**обязательно**) | — |
| `PORT` | Порт сервера | `3000` |
| `LOG_LEVEL` | Уровень логирования (`error`/`warn`/`info`/`debug`) | `info` |
| `NODE_ENV` | Режим работы (`development`/`production`) | `development` |
| `RERANKING_ENABLED` | Включить re-ranking через cross-encoder | `false` |
| `RERANKER_MODEL` | Модель reranker'а (ONNX, transformers.js) | `onnx-community/bge-reranker-v2-m3-ONNX` |
| `RERANK_TOP_N` | Сколько результатов оставить после re-ranking | `5` |
| `CANDIDATE_MULTIPLIER` | Во сколько раз больше кандидатов запросить у поиска | `3` |
| `HYBRID_SEARCH_ENABLED` | Включить гибридный поиск (BM25 + vector) | `false` |
| `SEARCH_ALPHA` | Вес векторного поиска в гибридном score (0..1), вес BM25 = `1 - alpha` | `0.7` |

> ⚠️ При включении `RERANKING_ENABLED=true` первый запрос скачает модель
> reranker'а (~570 МБ для мультиязычной `bge-reranker-v2-m3`) и закеширует её.

### Настройки RAG

Находятся в `src/services/rag.service.ts`:

| Параметр | Описание | По умолчанию |
|----------|----------|---------------|
| `model` | Модель генерации | `sonar-pro` |
| `topK` | Количество найденных чанков | `5` |
| `minScore` | Минимальная релевантность чанка | `0.3` |
| `avgScoreThreshold` | Минимальный средний score среди топ-результатов | `0.35` |
| `rerankTopN` | Сколько результатов оставить после rerank | `5` |
| `candidateMultiplier` | Множитель кандидатов для поиска | `3` |
| `searchAlpha` | Вес векторного поиска в гибридном score | `0.7` |

### Настройки чанкинга

Находятся в `src/services/chunking.service.ts`:

| Параметр | Описание | По умолчанию |
|----------|----------|---------------|
| `chunkSize` | Размер чанка (символы) | 1000–1200 |
| `overlap` | Перекрытие между чанками | 200–300 |
| `isCode` | Режим для кода (сохраняет переносы строк) | `true` |

## Запуск

### Режим разработки (hot reload)

```bash
npm run dev
```

### Продакшн режим

```bash
npm run build
npm start
```

Приложение будет доступно на <http://localhost:3000>.

## Docker

### Сборка и запуск

```bash
docker-compose up -d
```

### Просмотр логов

```bash
docker-compose logs -f
```

### Остановка

```bash
docker-compose down
```

### Пересборка после изменений

```bash
docker-compose up -d --build
```

Контейнер экспонирует порт `3000`, прокидывает `logs/` через volume и
содержит `HEALTHCHECK` на эндпоинте `/health`.

## API Endpoints

Базовый URL: `http://localhost:3000`

### POST `/api/upload`

Загрузка документа (`.txt` или `.pdf`, до 50 MB).

**Request:**
- Content-Type: `multipart/form-data`
- Body: `file` — файл

**Response:**

```json
{
  "success": true,
  "message": "Файл успешно загружен и обработан",
  "chunksCount": 42,
  "fileName": "document.pdf",
  "fileType": "pdf",
  "documentId": "doc_1784482543581_4l2fe86zl",
  "metadata": {
    "title": "Название документа",
    "author": "Автор",
    "pageCount": 100
  }
}
```

### GET `/api/progress`

SSE-стрим прогресса загрузки. Сервер отправляет события `progress` с полями
`percent`, `message`, `stage`, `status`, `detail` до завершения обработки.

### POST `/api/chat`

Задать вопрос по активному документу (без стриминга).

**Request:**

```json
{ "query": "Какая основная тема документа?" }
```

**Response:**

```json
{
  "answer": "Основная тема документа...",
  "sources": [
    {
      "text": "Фрагмент текста...",
      "score": 0.85,
      "rerankScore": 0.92,
      "vectorScore": 0.85,
      "bm25Score": 0.71,
      "hybridScore": 0.81,
      "metadata": { "pageNumber": 10 }
    }
  ]
}
```

> Поля `rerankScore`, `vectorScore`, `bm25Score`, `hybridScore` заполняются
> только если соответствующая опция включена.

### POST `/api/chat/stream`

SSE-стрим ответа. События:

| Событие | Data | Описание |
|---------|------|----------|
| `sources` | `{ sources: [...] }` | Найденные фрагменты до генерации |
| `token` | `{ text: "..." }` | Очередной токен ответа |
| `done` | `{ answer: "..." }` | Полный ответ |
| `error` | `{ error: "..." }` | Ошибка генерации |

Клиент может прервать генерацию закрытием соединения — сервер корректно
отменяет запрос через `AbortController`.

### DELETE `/api/chat/history`

Очистить историю чата.

```json
{ "success": true, "message": "История очищена" }
```

### GET `/api/status`

Проверить статус загруженного документа.

```json
{ "hasDocument": true, "chunksCount": 42 }
```

### GET `/api/storage/documents`

Список всех сохранённых документов и активный документ.

```json
{
  "documents": [
    {
      "id": "doc_...",
      "fileName": "document.pdf",
      "fileType": "pdf",
      "uploadedAt": "2026-07-19T20:35:00.000Z",
      "chunksCount": 42,
      "metadata": { "pageCount": 100 }
    }
  ],
  "activeDocumentId": "doc_..."
}
```

### POST `/api/storage/load/:documentId`

Сделать документ активным (переключение между документами).

### DELETE `/api/storage/documents/:documentId`

Удалить документ из хранилища (вместе с эмбеддингами).

### DELETE `/api/storage/clear`

Полностью очистить хранилище.

### GET `/health`

Health check для мониторинга.

```json
{ "status": "ok", "timestamp": "2026-07-26T13:45:28.000Z" }
```

## Логирование

### Структура логов

Логи хранятся в директории `logs/`:

```
logs/
├── combined.log    # Все логи
└── error.log        # Только ошибки
```

### Формат логов

```json
{
  "timestamp": "2026-07-26 14:45:28",
  "level": "info",
  "message": "RAG: search_completed",
  "service": "rag-app",
  "type": "rag",
  "operation": "search_completed",
  "resultsCount": 5,
  "scores": ["0.732", "0.696", "0.674", "0.664", "0.663"]
}
```

### Типы логов

- `request` — HTTP запросы
- `rag` — RAG операции (поиск, генерация)
- `pdf` — Обработка PDF файлов

### Уровни логирования

- `error` — Ошибки
- `warn` — Предупреждения
- `info` — Информационные сообщения
- `debug` — Отладочная информация

### Удаление логов

```bash
rm -rf logs/
```

## Тестирование

В директории `scripts/` находятся smoke- и e2e-скрипты для проверки
поисковых компонентов. Запуск вручную через `tsx`:

```bash
# Smoke-тест BM25
npx tsx scripts/smoke-bm25.ts

# Smoke-тест гибридного поиска
npx tsx scripts/smoke-hybrid.ts

# E2E: гибридный поиск + re-ranking
npx tsx scripts/e2e-hybrid-rerank.ts
```

Результаты e2e-прогона сохраняются в
`scripts/e2e-hybrid-rerank-results.json`.

## Как это работает

### 1. Chunking (разбиение на фрагменты)

- Текст разбивается на фрагменты по ~1200 символов с перекрытием 300 символов
- Для PDF сохраняется информация о структуре (таблицы, сноски, заголовки)
- Для кода сохраняются переносы строк и ищутся границы блоков `}`

### 2. Embeddings (эмбеддинги)

- Модель `pplx-embed-v1-0.6b`
- Matryoshka Dimensions (512) — баланс между качеством и размером
- Эмбеддинги кешируются в `storage/` и переиспользуются между перезапусками

### 3. Search (поиск)

- Запрос пользователя преобразуется в эмбеддинг
- **Векторный поиск**: косинусное сходство, топ-N кандидатов
  (N = `topK * candidateMultiplier`)
- **Гибридный поиск** (опционально): BM25 + векторный, итоговый score =
  `alpha * vectorScore + (1 - alpha) * bm25Score`
- Фильтрация по `minScore` (≥ 0.3) и `avgScoreThreshold` (≥ 0.35)
- **Re-ranking** (опционально): cross-encoder переоценивает кандидатов,
  оставляется `rerankTopN` лучших

### 4. Generation (генерация ответа)

- Модель `sonar-pro` для лучшего понимания контекста
- Строгий system prompt для минимизации галлюцинаций
- Указание источников в ответе с номерами `[1]`, `[2]` и т.д.
- История чата (до 10 сообщений) для контекста диалога
- Поддержка SSE-стриминга токенов и отмены через `AbortController`

## Ограничения

- Максимальный размер файла: **50 MB**
- Поддерживаемые форматы: `.txt`, `.pdf`
- Векторное хранилище — in-memory (но персистится в `storage/` между запусками)
- История чата ограничена **10 сообщениями**
- Re-ranking при первом включении скачивает модель (~570 МБ)

## Roadmap

- [x] Персистентное хранилище эмбеддингов
- [x] Поддержка нескольких документов с переключением
- [x] Re-ranking через cross-encoder
- [x] Гибридный поиск BM25 + vector
- [x] SSE-стриминг ответа и прогресса загрузки
- [ ] Внешнее векторное хранилище (PostgreSQL + pgvector / Qdrant)
- [ ] Аутентификация и мультитенантность
- [ ] Поддержка `.docx` / `.md` / `.html`
- [ ] Метрики качества поиска (recall@k, MRR)

## FAQ

**В: Можно ли использовать без re-ranking и гибридного поиска?**
О: Да. По умолчанию обе опции выключены — приложение работает как чисто
векторный RAG. Включение — через env-переменные.

**В: Что произойдёт при перезапуске сервера?**
О: Эмбеддинги и индексы документов загружаются из `storage/` автоматически
при старте (`storageService.init()` в `src/index.ts`).

**В: Куда скачается модель reranker'а?**
О: В кеш `transformers.js` (по умолчанию `~/.cache/huggingface`).

**В: Можно ли отключить историю чата?**
О: История хранится в памяти роута `/api/chat`. Очистить —
`DELETE /api/chat/history`.

## Contributing

PR приветствуются. Пожалуйста:

1. Сделайте fork и создайте ветку `feature/<name>`
2. Следуйте существующему стилю кода (strict TypeScript, Prettier/ESLint при наличии)
3. Добавьте тесты в `scripts/` для новой функциональности поиска
4. Обновите этот README при изменении публичного API или конфигурации
5. Откройте PR с описанием изменений

## Лицензия

MIT. См. `package.json`.

## Благодарности

- [Perplexity API](https://docs.perplexity.ai) — LLM и эмбеддинги
- [transformers.js](https://huggingface.co/docs/transformers.js) —
  ONNX cross-encoder в Node.js
- [wink-bm25-text-search](https://winkjs.org/wink-bm25-text-search/) —
  BM25-реализация
- [pdfjs-dist](https://mozilla.github.io/pdf.js/) — парсинг PDF
