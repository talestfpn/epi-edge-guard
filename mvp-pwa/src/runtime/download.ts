/** Sanitizes arbitrary text into a safe lowercase filename segment. */
export function sanitizeFileToken(value: string): string {
  return (
    value
      .trim()
      .toLowerCase()
      .replace(/[^a-z0-9._-]+/g, '_')
      .replace(/^_+|_+$/g, '') || 'export'
  );
}

/** Triggers a browser file download for raw text or CSV payloads. */
export function downloadText(
  filename: string,
  content: string,
  mimeType = 'text/plain;charset=utf-8',
): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/** Serializes `data` as pretty JSON and triggers a browser file download. */
export function downloadJson(filename: string, data: unknown): void {
  downloadText(
    filename,
    `${JSON.stringify(data, null, 2)}\n`,
    'application/json;charset=utf-8',
  );
}

/** Triggers a browser download from a `data:` image URL (e.g., anonymized PNG). */
export function downloadDataUrl(filename: string, dataUrl: string): void {
  const link = document.createElement('a');
  link.href = dataUrl;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
}
