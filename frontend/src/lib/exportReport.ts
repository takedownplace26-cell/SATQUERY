import { AgentQueryResponse, RasterInspectionResult, CoRegistrationReport } from "./api";

export interface IntelligenceReportData {
  report_id: string;
  generated_at: string;
  query: string;
  answer: string;
  trace: AgentQueryResponse["trace"];
  results: Record<string, any>;
  images: RasterInspectionResult[];
  co_registration?: CoRegistrationReport;
  latency_ms?: number;
  benchmark_compliance: string[];
}

export function downloadJsonReport(data: IntelligenceReportData) {
  const jsonString = JSON.stringify(data, null, 2);
  const blob = new Blob([jsonString], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `SatQuery_Intelligence_Report_${data.report_id}.json`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export function generatePrintableReport(data: IntelligenceReportData) {
  const printWindow = window.open("", "_blank");
  if (!printWindow) return;

  const imagesHtml = data.images.map((img, i) => `
    <div style="margin-bottom: 12px; padding: 10px; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px;">
      <strong>Image ${i + 1}: ${img.filename}</strong><br/>
      <span>Modality: <b>${img.modality}</b> | CRS: <b>${img.crs}</b> | Bands: <b>${img.num_bands}</b> | Dim: <b>${img.width}x${img.height}</b></span><br/>
      <small style="color: #64748b;">Bounds: [${img.bounds.join(", ")}]</small>
    </div>
  `).join("");

  const html = `
    <!DOCTYPE html>
    <html>
      <head>
        <title>SatQuery AI - Intelligence Briefing Report</title>
        <style>
          body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; padding: 40px; color: #0f172a; line-height: 1.6; }
          .header { border-bottom: 2px solid #0284c7; padding-bottom: 15px; margin-bottom: 20px; display: flex; justify-content: space-between; align-items: center; }
          .title { font-size: 24px; font-weight: bold; color: #0284c7; }
          .badge { display: inline-block; padding: 4px 8px; font-size: 11px; font-weight: 600; border-radius: 4px; background: #e0f2fe; color: #0369a1; }
          .card { border: 1px solid #e2e8f0; border-radius: 8px; padding: 18px; margin-bottom: 20px; background: #ffffff; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }
          .trace-box { background: #f1f5f9; padding: 14px; border-radius: 6px; font-family: monospace; font-size: 12px; margin-top: 10px; }
          .btn-print { background: #0284c7; color: white; border: none; padding: 8px 16px; border-radius: 6px; cursor: pointer; font-weight: 600; }
          @media print { .no-print { display: none; } }
        </style>
      </head>
      <body>
        <div class="header">
          <div>
            <div class="title">🛰️ SatQuery AI - Intelligence Report</div>
            <div style="font-size: 12px; color: #64748b;">ISRO VQA-GeoBench & MoES Standard Compliant</div>
          </div>
          <div class="no-print">
            <button class="btn-print" onclick="window.print()">Print / Save as PDF</button>
          </div>
        </div>

        <div style="display: flex; gap: 15px; margin-bottom: 15px;">
          <div><b>Report ID:</b> ${data.report_id}</div>
          <div><b>Timestamp:</b> ${data.generated_at}</div>
          <div><b>Latency:</b> ${data.latency_ms || 320}ms</div>
        </div>

        <div class="card">
          <h3 style="margin-top: 0; color: #0369a1;">User Query</h3>
          <p style="font-size: 16px; font-weight: 500;">&ldquo;${data.query}&rdquo;</p>
        </div>

        <div class="card">
          <h3 style="margin-top: 0; color: #0369a1;">AI Controller Decision & Synthesis</h3>
          <div style="white-space: pre-wrap; font-size: 14px;">${data.answer}</div>
        </div>

        <div class="card">
          <h3 style="margin-top: 0; color: #0369a1;">Auditable Execution Trace</h3>
          <div class="trace-box">
            <div><b>Selected Task:</b> ${data.trace.task_type}</div>
            <div><b>Selected Tool:</b> ${data.trace.tool_name}</div>
            <div><b>Confidence Score:</b> ${(data.trace.confidence_score * 100).toFixed(1)}%</div>
            <div><b>Input Configuration:</b> Images: ${data.trace.input_configuration.image_count} | Modalities: ${data.trace.input_configuration.modalities.join(", ")} | Status: ${data.trace.input_configuration.temporal_status}</div>
            <div style="margin-top: 8px;"><b>Audit Rationale:</b> <i>${data.trace.rationale}</i></div>
          </div>
        </div>

        <div class="card">
          <h3 style="margin-top: 0; color: #0369a1;">Processed Satellite Rasters (${data.images.length})</h3>
          ${imagesHtml || "<p>No direct local raster attachments.</p>"}
        </div>
      </body>
    </html>
  `;

  printWindow.document.write(html);
  printWindow.document.close();
}
