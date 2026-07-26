declare module 'wink-bm25-text-search' {
  export interface BM25Config {
    fldWeights: Record<string, number>;
  }

  export type PrepTask = (text: string) => string[];

  export interface BM25Engine {
    defineConfig(config: BM25Config): void;
    definePrepTasks(tasks: PrepTask[], field?: string): void;
    addDoc(doc: Record<string, unknown>, id: string | number): void;
    consolidate(): void;
    reset(): void;
    search(
      text: string,
      limit?: number,
      filter?: (doc: Record<string, unknown>, params: unknown) => boolean,
      params?: unknown,
    ): Array<[string | number, number]>;
  }

  const bm25Factory: () => BM25Engine;
  export default bm25Factory;
}
