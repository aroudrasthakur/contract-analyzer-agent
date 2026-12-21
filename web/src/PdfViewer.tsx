import { useEffect, useRef, useState, type CSSProperties } from "react";
import { getDocument, GlobalWorkerOptions, TextLayer, type PDFDocumentProxy, type RenderTask } from "pdfjs-dist";
import workerUrl from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import { documentUrl } from "./api";
import { highlightTextLayer, quotesForPage, type HighlightQuote } from "./pdfHighlight";

GlobalWorkerOptions.workerSrc = workerUrl;

interface Props {
  analysisId: string;
  page: number;
  zoom: number;
  fitWidth: boolean;
  highlights?: HighlightQuote[];
  onPageCount: (count: number) => void;
  onError: (message: string) => void;
}

export default function PdfViewer({
  analysisId,
  page,
  zoom,
  fitWidth,
  highlights = [],
  onPageCount,
  onError,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const textLayerRef = useRef<HTMLDivElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const [pdf, setPdf] = useState<PDFDocumentProxy | null>(null);
  const [width, setWidth] = useState(0);
  const [pageSize, setPageSize] = useState({ width: 0, height: 0, scale: 1 });
  const [ready, setReady] = useState(false);
  const [failed, setFailed] = useState(false);
  const textDivsRef = useRef<HTMLElement[]>([]);

  useEffect(() => {
    const parent = wrapRef.current?.parentElement;
    if (!parent) return;
    const update = () => setWidth(parent.clientWidth);
    update();
    const observer = new ResizeObserver(update);
    observer.observe(parent);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    let cancelled = false;
    setPdf(null);
    setReady(false);
    setFailed(false);
    onError("");
    const loading = getDocument({ url: documentUrl(analysisId) });
    loading.promise.then((document) => {
      if (!cancelled) {
        onPageCount(document.numPages);
        setPdf(document);
      }
    }).catch((error: unknown) => {
      if (!cancelled) {
        setFailed(true);
        onError(error instanceof Error ? error.message : "The PDF could not be loaded.");
      }
    });
    return () => {
      cancelled = true;
      void loading.destroy().catch(() => {});
    };
  }, [analysisId, onPageCount, onError]);

  useEffect(() => {
    if (!pdf || (fitWidth && width === 0)) return;
    let cancelled = false;
    let task: RenderTask | null = null;
    let textLayer: TextLayer | null = null;
    setReady(false);
    setFailed(false);
    textDivsRef.current = [];
    onError("");
    const render = async () => {
      try {
        const pdfPage = await pdf.getPage(Math.min(Math.max(page, 1), pdf.numPages));
        if (cancelled) return;
        const base = pdfPage.getViewport({ scale: 1 });
        const scale = fitWidth ? Math.max(0.2, (width - 38) / base.width) : zoom;
        const viewport = pdfPage.getViewport({ scale });
        const canvas = canvasRef.current;
        const textLayerEl = textLayerRef.current;
        if (!canvas || !textLayerEl) return;
        const context = canvas.getContext("2d");
        if (!context) return;
        const pixelRatio = window.devicePixelRatio || 1;
        canvas.width = Math.floor(viewport.width * pixelRatio);
        canvas.height = Math.floor(viewport.height * pixelRatio);
        canvas.style.width = `${viewport.width}px`;
        canvas.style.height = `${viewport.height}px`;
        const pageEl = textLayerEl.parentElement;
        if (pageEl) {
          pageEl.style.width = `${viewport.width}px`;
          pageEl.style.height = `${viewport.height}px`;
          pageEl.style.setProperty("--scale-factor", String(scale));
        }
        setPageSize({ width: viewport.width, height: viewport.height, scale });
        task = pdfPage.render({
          canvasContext: context,
          viewport,
          transform: pixelRatio === 1 ? undefined : [pixelRatio, 0, 0, pixelRatio, 0, 0],
        });
        await task.promise;
        if (cancelled) return;
        textLayerEl.replaceChildren();
        try {
          const textContent = await pdfPage.getTextContent();
          if (cancelled) return;
          textLayer = new TextLayer({
            textContentSource: textContent,
            container: textLayerEl,
            viewport,
          });
          await textLayer.render();
          if (!cancelled) textDivsRef.current = textLayer.textDivs;
        } catch {
          textDivsRef.current = [];
        }
        if (!cancelled) setReady(true);
      } catch (error) {
        if (!cancelled) {
          setFailed(true);
          onError(error instanceof Error ? error.message : "The PDF could not be rendered.");
        }
      }
    };
    void render();
    return () => {
      cancelled = true;
      task?.cancel();
      textLayer?.cancel();
    };
  }, [pdf, page, zoom, fitWidth, width, onError]);

  useEffect(() => {
    const textLayerEl = textLayerRef.current;
    if (!ready || !textLayerEl) return;
    const first = highlightTextLayer(textDivsRef.current, quotesForPage(highlights, page));
    first?.scrollIntoView({ block: "center", inline: "nearest" });
  }, [ready, highlights, page]);

  return (
    <div className="pdf-stage" ref={wrapRef}>
      {!ready && !failed && <p className="muted pdf-loading" role="status">Loading document…</p>}
      <div
        className="pdf-page"
        style={{
          width: pageSize.width || undefined,
          height: pageSize.height || undefined,
          visibility: ready ? "visible" : "hidden",
          "--scale-factor": String(pageSize.scale),
        } as CSSProperties}
      >
        <canvas ref={canvasRef} aria-label={`Contract page ${page}`} />
        <div className="textLayer" ref={textLayerRef} />
      </div>
    </div>
  );
}
