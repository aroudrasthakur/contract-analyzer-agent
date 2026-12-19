import { useEffect, useRef, useState } from "react";
import { getDocument, GlobalWorkerOptions, type PDFDocumentProxy, type RenderTask } from "pdfjs-dist";
import workerUrl from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import { documentUrl } from "./api";

GlobalWorkerOptions.workerSrc = workerUrl;

interface Props {
  analysisId: string;
  page: number;
  zoom: number;
  fitWidth: boolean;
  onPageCount: (count: number) => void;
  onError: (message: string) => void;
}

export default function PdfViewer({ analysisId, page, zoom, fitWidth, onPageCount, onError }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const [pdf, setPdf] = useState<PDFDocumentProxy | null>(null);
  const [width, setWidth] = useState(0);
  const [ready, setReady] = useState(false);
  const [failed, setFailed] = useState(false);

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
    setReady(false);
    setFailed(false);
    onError("");
    const render = async () => {
      try {
        const pdfPage = await pdf.getPage(Math.min(Math.max(page, 1), pdf.numPages));
        if (cancelled) return;
        const base = pdfPage.getViewport({ scale: 1 });
        const scale = fitWidth ? Math.max(0.2, (width - 38) / base.width) : zoom;
        const viewport = pdfPage.getViewport({ scale });
        const canvas = canvasRef.current;
        if (!canvas) return;
        const context = canvas.getContext("2d");
        if (!context) return;
        const pixelRatio = window.devicePixelRatio || 1;
        canvas.width = Math.floor(viewport.width * pixelRatio);
        canvas.height = Math.floor(viewport.height * pixelRatio);
        canvas.style.width = `${viewport.width}px`;
        canvas.style.height = `${viewport.height}px`;
        task = pdfPage.render({
          canvasContext: context,
          viewport,
          transform: pixelRatio === 1 ? undefined : [pixelRatio, 0, 0, pixelRatio, 0, 0],
        });
        await task.promise;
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
    };
  }, [pdf, page, zoom, fitWidth, width, onError]);

  return (
    <div className="pdf-stage" ref={wrapRef}>
      {!ready && !failed && <p className="muted pdf-loading" role="status">Loading document…</p>}
      <canvas ref={canvasRef} aria-label={`Contract page ${page}`} style={{ visibility: ready ? "visible" : "hidden" }} />
    </div>
  );
}
