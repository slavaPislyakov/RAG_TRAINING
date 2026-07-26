import { parse, Node } from 'acorn';
import { Chunk } from '../types';

/**
 * Метаданные чанка кода, полученного через AST-разбор.
 */
export interface CodeChunkMetadata {
  language?: string;
  nodeType?: string;
  name?: string;
  codeBlock?: boolean;
}

interface Segment {
  text: string;
  isCode: boolean;
  language?: string;
}

export class ChunkingService {
  /**
   * Разделяет текст на чанки с перекрытием.
   *
   * Для текста со смешанным содержимым (проза + fenced code-блоки)
   * предпочтительнее использовать {@link chunkMixedContent}.
   *
   * @param text Исходный текст
   * @param chunkSize Размер чанка в символах (по умолчанию 1000)
   * @param overlap Перекрытие между чанками в символах (по умолчанию 200)
   * @param isCode Флаг, указывающий что текст содержит код
   * @returns Массив чанков
   */
  chunkText(
    text: string,
    chunkSize: number = 1000,
    overlap: number = 200,
    isCode: boolean = false
  ): Chunk[] {
    const chunks: Chunk[] = [];
    let start = 0;
    let chunkId = 0;

    // Для кода сохраняем структуру, для обычного текста - сжимаем
    const cleanText = isCode ? text.trim() : text.replace(/\s+/g, ' ').trim();

    while (start < cleanText.length) {
      let end = start + chunkSize;

      if (end < cleanText.length) {
        const searchStart = Math.max(start, end - overlap);
        const searchEnd = Math.min(cleanText.length, end + overlap);
        const searchText = cleanText.slice(searchStart, searchEnd);
        
        let breakPoint = -1;

        if (isCode) {
          // Для кода ищем границы блоков: } или пустые строки
          const codeBreakMatch = searchText.match(/\}\s*\n|\n\s*\n/);
          if (codeBreakMatch) {
            const matchIndex = searchText.indexOf(codeBreakMatch[0]) + codeBreakMatch[0].length;
            breakPoint = searchStart + matchIndex;
          }
        } else {
          // Для обычного текста ищем конец предложения
          const sentenceEndMatch = searchText.match(/[.!?]\s+/g);
          if (sentenceEndMatch) {
            const lastMatch = sentenceEndMatch[sentenceEndMatch.length - 1];
            const matchIndex = searchText.lastIndexOf(lastMatch) + lastMatch.length;
            breakPoint = searchStart + matchIndex;
          }
        }

        if (breakPoint > 0) {
          end = breakPoint;
        }
      } else {
        end = cleanText.length;
      }

      const chunkText = cleanText.slice(start, end).trim();
      
      if (chunkText.length > 0) {
        chunks.push({
          id: `chunk-${chunkId}`,
          text: chunkText,
          metadata: {
            start,
            end,
            length: chunkText.length,
            isCode
          }
        });
        chunkId++;
      }

      // Следующий чанк начинается с учетом перекрытия
      start = end - overlap;
      
      // Защита от бесконечного цикла
      const lastChunk = chunks[chunks.length - 1];
      const lastChunkStart = lastChunk?.metadata?.start as number | undefined;
      if (lastChunkStart !== undefined && start <= lastChunkStart) {
        start = end;
      }
    }

    return chunks;
  }

  /**
   * Разбивает текст со смешанным содержимым: проза чередуется с
   * fenced code-блоками (```...```). Проза дробится по предложениям,
   * код — через AST-парсер (acorn) с сохранением логических блоков
   * (функций, классов, объявлений). Если код не парсится — fallback
   * на brace-based разбиение.
   *
   * @param text Исходный текст (например, глава книги по паттернам)
   * @param chunkSize Целевой размер чанка в символах
   * @param overlap Перекрытие для прозы в символах
   * @returns Массив чанков с метаданными типа контента
   */
  chunkMixedContent(
    text: string,
    chunkSize: number = 1200,
    overlap: number = 300
  ): Chunk[] {
    const segments = this.splitIntoSegments(text);
    const chunks: Chunk[] = [];
    let chunkId = 0;

    for (const segment of segments) {
      const segmentChunks = segment.isCode
        ? this.chunkCode(segment.text, chunkSize, segment.language)
        : this.chunkText(segment.text, chunkSize, overlap, false);

      for (const c of segmentChunks) {
        chunks.push({
          id: `chunk-${chunkId++}`,
          text: c.text,
          metadata: {
            ...c.metadata,
            ...(segment.isCode
              ? { isCode: true, language: segment.language, codeBlock: true }
              : { isCode: false })
          }
        });
      }
    }

    return chunks;
  }

  /**
   * Разбивает исходный текст на чередующиеся сегменты прозы и
   * fenced code-блоков. Язык определяется по info-строке ограды.
   */
  private splitIntoSegments(text: string): Segment[] {
    const segments: Segment[] = [];
    // ``` с optional языком, до следующей ```
    const fenceRegex = /```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```/g;

    let lastIndex = 0;
    let match: RegExpExecArray | null;

    while ((match = fenceRegex.exec(text)) !== null) {
      // Текст до code-блока — проза
      if (match.index > lastIndex) {
        const prose = text.slice(lastIndex, match.index);
        if (prose.trim()) {
          segments.push({ text: prose, isCode: false });
        }
      }

      const language = match[1] || undefined;
      const code = match[2];
      if (code.trim()) {
        segments.push({ text: code, isCode: true, language });
      }

      lastIndex = fenceRegex.lastIndex;
    }

    // Хвост после последнего code-блока
    if (lastIndex < text.length) {
      const tail = text.slice(lastIndex);
      if (tail.trim()) {
        segments.push({ text: tail, isCode: false });
      }
    }

    return segments;
  }

  /**
   * AST-based chunking JavaScript/TypeScript кода.
   *
   * Стратегия:
   *  - Парсим код через acorn (ecmaVersion latest, allowReturnOutsideFunction
   *    для устойчивости к фрагментам из книги).
   *  - Идём по топ-уровневым узлам. Каждый узел — кандидат в чанк.
   *  - Накапливаем узлы в текущий чанк, пока не превысим chunkSize,
   *    затем начинаем новый. Крупные узлы (функции/классы) оставляем целиком,
   *    даже если они больше chunkSize — целостность важнее размера.
   *  - В метаданные пишем nodeType и name (если есть) — это даёт RAG
   *    контекст о том, к какой сущности относится чанк.
   *  - При ошибке парсинга — fallback на brace-based chunking.
   */
  private chunkCode(
    code: string,
    chunkSize: number,
    language?: string
  ): Chunk[] {
    const trimmed = code.trim();
    if (trimmed.length === 0) return [];

    // AST-парсинг имеет смысл только для JS/TS-подобных языков.
    // Для остальных — fallback на brace-based.
    const astSupported = !language || /^(js|javascript|ts|typescript|jsx|tsx|node)$/i.test(language);
    if (!astSupported) {
      return this.chunkCodeFallback(trimmed, chunkSize, language);
    }

    try {
      const ast = parse(trimmed, {
        ecmaVersion: 'latest',
        sourceType: 'module',
        allowReturnOutsideFunction: true,
        allowAwaitOutsideFunction: true,
        allowImportExportEverywhere: true,
        locations: true,
      }) as unknown as { body: Node[] };

      return this.chunkByAstNodes(ast.body, trimmed, chunkSize, language);
    } catch {
      // Фрагмент кода из книги может быть неполным (вырезка) —
      // тогда парсинг падает. Падаем на brace-based fallback.
      return this.chunkCodeFallback(trimmed, chunkSize, language);
    }
  }

  /**
   * Группирует топ-уровневые AST-узлы в чанки по chunkSize.
   */
  private chunkByAstNodes(
    nodes: Node[],
    source: string,
    chunkSize: number,
    language?: string
  ): Chunk[] {
    const chunks: Chunk[] = [];
    let chunkId = 0;
    let buffer = '';
    let bufferNodes: Node[] = [];

    const flush = () => {
      if (buffer.trim().length === 0) return;
      const lastNode = bufferNodes[bufferNodes.length - 1];
      const firstNode = bufferNodes[0];
      chunks.push({
        id: `chunk-${chunkId++}`,
        text: buffer.trim(),
        metadata: {
          length: buffer.trim().length,
          isCode: true,
          codeBlock: true,
          language,
          nodeType: this.nodeTypeName(lastNode),
          name: this.nodeName(firstNode) || this.nodeName(lastNode),
          nodesCount: bufferNodes.length,
        },
      });
      buffer = '';
      bufferNodes = [];
    };

    for (const node of nodes) {
      const slice = this.nodeText(node, source);
      if (slice.length === 0) continue;

      // Крупный узел (функция/класс) отдаём целиком, не смешивая с буфером.
      const isLarge = slice.length > chunkSize;
      const isStructural = this.isStructuralNode(node);

      if (isStructural && isLarge) {
        flush();
        chunks.push({
          id: `chunk-${chunkId++}`,
          text: slice.trim(),
          metadata: {
            length: slice.trim().length,
            isCode: true,
            codeBlock: true,
            language,
            nodeType: this.nodeTypeName(node),
            name: this.nodeName(node),
            nodesCount: 1,
          },
        });
        continue;
      }

      // Если добавление узла переполнит чанк — сначала сбрасываем буфер.
      if (buffer.length > 0 && buffer.length + slice.length + 1 > chunkSize) {
        flush();
      }

      buffer += (buffer.length > 0 ? '\n\n' : '') + slice;
      bufferNodes.push(node);
    }

    flush();
    return chunks;
  }

  /**
   * Fallback-разбиение кода по границам `}` и пустым строкам,
   * когда AST-парсинг невозможен (не JS или синтаксическая ошибка).
   */
  private chunkCodeFallback(
    code: string,
    chunkSize: number,
    language?: string
  ): Chunk[] {
    const chunks: Chunk[] = [];
    let chunkId = 0;
    let start = 0;

    while (start < code.length) {
      let end = start + chunkSize;

      if (end < code.length) {
        const searchStart = Math.max(start, end - Math.min(200, chunkSize / 4));
        const searchEnd = Math.min(code.length, end + 200);
        const searchText = code.slice(searchStart, searchEnd);
        const breakMatch = searchText.match(/\}\s*\n|\n\s*\n/);
        if (breakMatch) {
          end = searchStart + searchText.indexOf(breakMatch[0]) + breakMatch[0].length;
        }
      } else {
        end = code.length;
      }

      const chunkText = code.slice(start, end).trim();
      if (chunkText.length > 0) {
        chunks.push({
          id: `chunk-${chunkId++}`,
          text: chunkText,
          metadata: {
            start,
            end,
            length: chunkText.length,
            isCode: true,
            codeBlock: true,
            language,
          },
        });
      }

      start = end;
      if (end >= code.length) break;
    }

    return chunks;
  }

  // --- AST helpers ---

  private nodeText(node: Node, source: string): string {
    // acorn с locations даёт start/end как индексы в исходной строке
    const start = (node as unknown as { start: number }).start;
    const end = (node as unknown as { end: number }).end;
    if (typeof start !== 'number' || typeof end !== 'number') return '';
    return source.slice(start, end);
  }

  private isStructuralNode(node: Node): boolean {
    const t = (node as unknown as { type: string }).type;
    return [
      'FunctionDeclaration',
      'ClassDeclaration',
      'FunctionExpression',
      'ArrowFunctionExpression',
      'ClassExpression',
      'MethodDefinition',
    ].includes(t);
  }

  private nodeTypeName(node: Node): string {
    return (node as unknown as { type: string }).type || 'Unknown';
  }

  private nodeName(node: Node | undefined): string | undefined {
    if (!node) return undefined;
    const n = node as unknown as {
      type: string;
      id?: { name?: string } | null;
      key?: { name?: string; value?: string } | null;
      declaration?: { id?: { name?: string } | null } | null;
    };

    if (n.id?.name) return n.id.name;
    if (n.key?.name) return n.key.name;
    if (n.key?.value) return n.key.value;
    if (n.declaration?.id?.name) return n.declaration.id.name;
    return undefined;
  }
}
