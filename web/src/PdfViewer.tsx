import { useEffect, useRef, useState } from "react";
import { getDocument, GlobalWorkerOptions } from "pdfjs-dist";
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

export default function PdfViewer({
  analysisId,
  page,
  zoom,
  fitWidth,
  onPageCount,
  onError,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    let cancelled = false;
    const render = async () => {
      try {
        const loading = getDocument({ url: documentUrl(analysisId) });
        const pdf = await loading.promise;
        if (cancelled) return;
        onPageCount(pdf.numPages);
        const pageNumber = Math.min(Math.max(page, 1), pdf.numPages);
        const pdfPage = await pdf.getPage(pageNumber);
        const base = pdfPage.getViewport({ scale: 1 });
        const width = wrapRef.current?.clientWidth || base.width;
        const scale = fitWidth ? Math.max(0.4, (width - 32) / base.width) : zoom;
        const viewport = pdfPage.getViewport({ scale });
        const canvas = canvasRef.current;
        if (!canvas) return;
        const context = canvas.getContext("2d");
        if (!context) return;
        canvas.width = viewport.width;
        canvas.height = viewport.height;
        await pdfPage.render({ canvasContext: context, viewport }).promise;
        if (!cancelled) setReady(true);
      } catch (error) {
        if (!cancelled) {
          onError(error instanceof Error ? error.message : "The PDF could not be rendered.");
        }
      }
    };
    void render();
    return () => {
      cancelled = true;
    };
  }, [analysisId, page, zoom, fitWidth, onPageCount, onError]);

  return (
    <div className="pdf-stage" ref={wrapRef}>
      {!ready && <p className="muted">Loading document…</p>}
      <canvas ref={canvasRef} aria-label={`Contract page ${page}`} />
    </div>
  );
}
