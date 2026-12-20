/**
 * Generates deterministic 5-channel sample time-series telemetry (150 rows)
 * with baseline operation (rows 1-100, 126-150) and a burst anomaly segment
 * (rows 101-125), matching examples/sample_client_telemetry.csv schema.
 */
export function generateSampleTelemetryCsv(rows = 150) {
  const lines = ['cpu_util,mem_util,disk_io,net_tx,net_rx'];
  for (let i = 0; i < rows; i += 1) {
    const t = i / 10;
    const isBurst = i >= 100 && i < 125;
    const wave = Math.sin(t * 0.9);
    const cosWave = Math.cos(t * 0.7);
    const jitter = ((i * 17) % 11) * 0.008;
    const cpu = isBurst ? 0.91 + 0.04 * wave + jitter : 0.24 + 0.06 * wave + jitter;
    const mem = isBurst ? 0.87 + 0.03 * cosWave + jitter : 0.36 + 0.04 * cosWave + jitter;
    const disk = isBurst ? 0.84 + 0.05 * wave : 0.16 + 0.03 * wave;
    const netTx = isBurst ? 0.94 + 0.03 * cosWave : 0.21 + 0.04 * cosWave;
    const netRx = isBurst ? 0.88 + 0.04 * wave : 0.28 + 0.04 * wave;
    lines.push([cpu, mem, disk, netTx, netRx].map((v) => v.toFixed(4)).join(','));
  }
  return `${lines.join('\n')}\n`;
}

export function triggerCsvDownload(filename, csvText) {
  const blob = new Blob([csvText], { type: 'text/csv;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.setAttribute('download', filename);
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}
