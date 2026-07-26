import * as pdfjsLib from 'pdfjs-dist/legacy/build/pdf.mjs';
import { Chunk } from '../types';

// Настройка worker для pdfjs-dist (legacy build для Node.js)
pdfjsLib.GlobalWorkerOptions.workerSrc = 'pdfjs-dist/legacy/build/pdf.worker.mjs';

export interface PDFExtractionResult {
  text: string;
  metadata: {
    title?: string;
    author?: string;
    subject?: string;
    creator?: string;
    producer?: string;
    pageCount: number;
  };
  sections: PDFSection[];
}

export interface PDFSection {
  type: 'text' | 'table' | 'footnote' | 'header' | 'list';
  content: string;
  pageNumber: number;
  metadata?: Record<string, unknown>;
}

export class PDFService {
  /**
   * Извлекает текст и структуру из PDF файла
   * @param buffer Буфер с содержимым PDF файла
   * @returns Результат извлечения с текстом, метаданными и секциями
   */
  async extractFromBuffer(buffer: Buffer): Promise<PDFExtractionResult> {
    try {
      // Загружаем PDF с поддержкой кириллицы через стандартный CMap
      const loadingTask = pdfjsLib.getDocument({
        data: new Uint8Array(buffer),
        standardFontDataUrl: 'https://cdn.jsdelivr.net/npm/pdfjs-dist@4.0.379/legacy/standard_fonts/',
        useSystemFonts: true,
      } as pdfjsLib.GlobalWorkerOptions);

      const pdfDocument = await loadingTask.promise;
      
      // Извлекаем метаданные
      const metadataInfo = await pdfDocument.getMetadata();
      const metadata = {
        title: (metadataInfo.info as Record<string, unknown>)?.Title as string | undefined,
        author: (metadataInfo.info as Record<string, unknown>)?.Author as string | undefined,
        subject: (metadataInfo.info as Record<string, unknown>)?.Subject as string | undefined,
        creator: (metadataInfo.info as Record<string, unknown>)?.Creator as string | undefined,
        producer: (metadataInfo.info as Record<string, unknown>)?.Producer as string | undefined,
        pageCount: pdfDocument.numPages
      };

      // Извлекаем текст со всех страниц
      const sections: PDFSection[] = [];
      let fullText = '';

      for (let pageNum = 1; pageNum <= pdfDocument.numPages; pageNum++) {
        const page = await pdfDocument.getPage(pageNum);
        const textContent = await page.getTextContent();

        // Собираем текст со страницы
        let pageText = '';
        let lastY: number | null = null;

        for (const item of textContent.items) {
          if ('str' in item && item.str) {
            const str = item.str;
            const y = 'transform' in item ? item.transform[5] : 0;

            // Добавляем перенос строки при смене позиции Y
            if (lastY !== null && Math.abs(y - lastY) > 5) {
              pageText += '\n';
            }

            pageText += str;
            lastY = y;
          }
        }

        // Добавляем страницу как секцию
        if (pageText.trim()) {
          sections.push({
            type: 'text',
            content: pageText.trim(),
            pageNumber: pageNum
          });
          fullText += pageText + '\n\n';
        }
      }

      // Разбиваем на структурированные секции
      const structuredSections = this.extractSections(fullText, pdfDocument.numPages);

      return {
        text: fullText.trim(),
        metadata,
        sections: structuredSections.length > 0 ? structuredSections : sections
      };
    } catch (error) {
      console.error('Error parsing PDF:', error);
      throw new Error('Не удалось извлечь содержимое PDF файла: ' + (error instanceof Error ? error.message : String(error)));
    }
  }

  /**
   * Извлекает структурированные секции из текста PDF
   * @param text Полный текст документа
   * @param totalPages Общее количество страниц
   * @returns Массив секций с типами
   */
  private extractSections(text: string, totalPages: number): PDFSection[] {
    const sections: PDFSection[] = [];
    const lines = text.split('\n');
    
    let currentPage = 1;
    let currentSection: PDFSection | null = null;
    let footnoteBuffer: string[] = [];
    let isInFootnote = false;
    let isInTable = false;
    let tableBuffer: string[] = [];

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i].trim();
      
      if (line.length === 0) {
        // Пустая строка может означать конец секции
        if (isInTable && tableBuffer.length > 0) {
          // Завершаем таблицу
          sections.push({
            type: 'table',
            content: this.formatTable(tableBuffer),
            pageNumber: currentPage,
            metadata: { rows: tableBuffer.length }
          });
          tableBuffer = [];
          isInTable = false;
        }
        continue;
      }

      // Определяем номер страницы (обычно в формате "Page X of Y" или просто число)
      const pageMatch = line.match(/^page\s*(\d+)/i) || line.match(/^(\d+)\s*\/\s*(\d+)$/);
      if (pageMatch) {
        currentPage = parseInt(pageMatch[1]);
        continue;
      }

      // Определяем заголовки (обычно короткие строки с заглавными буквами или числами)
      if (this.isHeader(line)) {
        if (currentSection) {
          sections.push(currentSection);
        }
        currentSection = {
          type: 'header',
          content: line,
          pageNumber: currentPage
        };
        continue;
      }

      // Определяем сноски (строки, начинающиеся с цифры или символа сноски)
      if (this.isFootnoteStart(line)) {
        isInFootnote = true;
        footnoteBuffer.push(line);
        continue;
      }

      // Определяем таблицы (строки с множественными пробелами или табуляциями)
      if (this.isTableRow(line)) {
        isInTable = true;
        tableBuffer.push(line);
        continue;
      }

      // Определяем списки (строки, начинающиеся с маркера)
      if (this.isListItem(line)) {
        if (currentSection && currentSection.type !== 'list') {
          sections.push(currentSection);
          currentSection = null;
        }
        sections.push({
          type: 'list',
          content: line,
          pageNumber: currentPage
        });
        continue;
      }

      // Обычный текст
      if (!currentSection) {
        currentSection = {
          type: 'text',
          content: line,
          pageNumber: currentPage
        };
      } else if (currentSection.type === 'text') {
        currentSection.content += ' ' + line;
      } else {
        sections.push(currentSection);
        currentSection = {
          type: 'text',
          content: line,
          pageNumber: currentPage
        };
      }
    }

    // Добавляем последнюю секцию
    if (currentSection) {
      sections.push(currentSection);
    }

    // Добавляем сноски если есть
    if (footnoteBuffer.length > 0) {
      sections.push({
        type: 'footnote',
        content: footnoteBuffer.join('\n'),
        pageNumber: currentPage,
        metadata: { count: footnoteBuffer.length }
      });
    }

    return sections;
  }

  /**
   * Проверяет, является ли строка заголовком
   */
  private isHeader(line: string): boolean {
    // Заголовки обычно короткие и содержат ключевые слова
    const headerPatterns = [
      /^(Глава|Глава|Раздел|Section|Chapter|PART|ЧАСТЬ)\s*\d*/i,
      /^[IVXLCDM]+\.\s+/, // Римские цифры
      /^\d+\.\s+[А-ЯA-Z]/, // Нумерованные заголовки
      /^[А-ЯA-Z][А-ЯA-Z\s]{3,30}$/ // Заголовки в верхнем регистре
    ];
    
    return headerPatterns.some(pattern => pattern.test(line)) && line.length < 100;
  }

  /**
   * Проверяет, является ли строка началом сноски
   */
  private isFootnoteStart(line: string): boolean {
    // Сноски обычно начинаются с цифры, звездочки или символа сноски
    return /^(\d+|\*|†|‡|§|¶)\s/.test(line) && line.length < 200;
  }

  /**
   * Проверяет, является ли строка частью таблицы
   */
  private isTableRow(line: string): boolean {
    // Таблицы имеют множественные пробелы или табуляции между колонками
    const parts = line.split(/\s{2,}|\t/);
    return parts.length >= 2 && parts.every(p => p.trim().length > 0);
  }

  /**
   * Проверяет, является ли строка элементом списка
   */
  private isListItem(line: string): boolean {
    // Списки начинаются с маркеров
    return /^[•●○◦\-*]\s/.test(line) || /^\d+[.)]\s/.test(line);
  }

  /**
   * Форматирует таблицу в текстовый формат
   */
  private formatTable(rows: string[]): string {
    if (rows.length === 0) return '';
    
    // Находим максимальную ширину каждой колонки
    const columns = rows.map(row => row.split(/\s{2,}|\t/));
    const maxWidths: number[] = [];
    
    columns.forEach(row => {
      row.forEach((cell, i) => {
        maxWidths[i] = Math.max(maxWidths[i] || 0, cell.trim().length);
      });
    });

    // Форматируем таблицу
    return rows.map(row => {
      const cells = row.split(/\s{2,}|\t/);
      return cells.map((cell, i) => 
        cell.trim().padEnd(maxWidths[i] || 0)
      ).join(' | ');
    }).join('\n');
  }

  /**
   * Результат извлечения чанков из PDF
   */
  async extractChunks(
    buffer: Buffer,
    chunkSize: number = 1200,
    overlap: number = 300
  ): Promise<{ chunks: Chunk[]; metadata: PDFExtractionResult['metadata'] }> {
    const result = await this.extractFromBuffer(buffer);
    const chunks: Chunk[] = [];
    let chunkId = 0;

    // Объединяем весь текст с сохранением структуры
    let fullText = '';
    
    for (const section of result.sections) {
      // Добавляем маркер типа секции для лучшего контекста
      const prefix = this.getSectionPrefix(section.type);
      fullText += prefix + section.content + '\n\n';
    }

    // Разбиваем на чанки с учетом структуры
    // Убираем точки между словами (артефакты PDF) и лишние пробелы
    let cleanText = fullText
      .replace(/\.([а-яёa-z])/gi, ' $1') // Точка перед буквой -> пробел
      .replace(/\s+/g, ' ')
      .trim();
    let start = 0;

    while (start < cleanText.length) {
      let end = start + chunkSize;

      if (end < cleanText.length) {
        // Ищем конец предложения
        const searchStart = Math.max(end - overlap, start);
        const searchEnd = Math.min(end + overlap, cleanText.length);
        const searchText = cleanText.slice(searchStart, searchEnd);
        
        const sentenceEndMatch = searchText.match(/[.!?]\s+/g);
        
        if (sentenceEndMatch) {
          const lastMatch = sentenceEndMatch[sentenceEndMatch.length - 1];
          const matchIndex = searchText.lastIndexOf(lastMatch) + lastMatch.length;
          end = searchStart + matchIndex;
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
            source: 'pdf',
            documentTitle: result.metadata.title,
            totalPages: result.metadata.pageCount
          }
        });
        chunkId++;
      }

      start = end - overlap;
      
      // Защита от бесконечного цикла
      if (chunks.length > 0 && start <= (chunks[chunks.length - 1].metadata?.start as number)) {
        start = end;
      }
    }

    return { chunks, metadata: result.metadata };
  }

  /**
   * Возвращает префикс для типа секции
   */
  private getSectionPrefix(type: PDFSection['type']): string {
    const prefixes: Record<string, string> = {
      header: '[ЗАГОЛОВОК] ',
      table: '[ТАБЛИЦА] ',
      footnote: '[СНОСКА] ',
      list: '[СПИСОК] ',
      text: ''
    };
    return prefixes[type] || '';
  }
}
