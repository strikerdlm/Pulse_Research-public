export function formatCreatedAt(iso: string): string {
  const date = new Date(iso);
  return iso && Number.isFinite(date.getTime())
    ? date.toISOString().slice(0, 19).replace("T", " ") + "Z"
    : "Date unavailable";
}
