export default function Controls({
  demonstrationCount,
  downloadDemonstrations,
  clearDemonstrations,
}: {
  demonstrationCount: number;
  downloadDemonstrations: () => void;
  clearDemonstrations: () => void;
}) {
  return (
    <div
      style={{
        backgroundColor: "#1e293b",
        padding: "1.25rem",
        borderRadius: "0.5rem",
        fontSize: "0.875rem",
      }}
    >
      <h3
        style={{
          fontSize: "1rem",
          fontWeight: "bold",
          marginBottom: "0.5rem",
          color: "#94a3b8",
        }}
      >
        Controls (User Mode)
      </h3>
      <ul
        style={{
          paddingLeft: "1.25rem",
          margin: 0,
          display: "flex",
          flexDirection: "column",
          gap: "0.25rem",
        }}
      >
        <li>
          <b>Left / A:</b> Move Left
        </li>
        <li>
          <b>Right / D:</b> Move Right
        </li>
        <li>
          <b>Up / W:</b> Rotate
        </li>
        <li>
          <b>Down / S:</b> Soft Drop
        </li>
        <li>
          <b>Space:</b> Hard Drop
        </li>
      </ul>
      <div
        style={{
          borderTop: "1px solid #475569",
          marginTop: "1rem",
          paddingTop: "0.75rem",
        }}
      >
        <div style={{ color: "#cbd5e1", marginBottom: "0.5rem" }}>
          Saved placements: <b>{demonstrationCount}</b>
        </div>
        <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
          <button
            type="button"
            onClick={downloadDemonstrations}
            disabled={demonstrationCount === 0}
            style={{ padding: "0.35rem 0.6rem", cursor: "pointer" }}
          >
            Download data
          </button>
          <button
            type="button"
            onClick={clearDemonstrations}
            disabled={demonstrationCount === 0}
            style={{ padding: "0.35rem 0.6rem", cursor: "pointer" }}
          >
            Clear
          </button>
        </div>
      </div>
    </div>
  );
}
