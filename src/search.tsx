import {
  List,
  ActionPanel,
  Action,
  Icon,
  Color,
  showToast,
  Toast,
  openExtensionPreferences,
  useNavigation,
} from "@raycast/api";
import { useState, useEffect, useCallback } from "react";
import { useCachedPromise } from "@raycast/utils";
import {
  searchDesktop,
  getIndexedCount,
  SearchResult,
  FileType,
  TYPE_ICONS,
} from "./lib/core";
import ImageSearchCommand from "./image-search";

// ── Type styling ──────────────────────────────────────────────────────────────

const TYPE_COLORS: Record<FileType, Color> = {
  image: Color.Magenta,
  audio: Color.Yellow,
  pdf: Color.Orange,
  text: Color.Blue,
  video: Color.Purple,
  code: Color.Green,
};

function typeTag(fileType: FileType) {
  return {
    tag: { value: fileType, color: TYPE_COLORS[fileType] },
    tooltip: `File type: ${fileType}`,
  };
}

function scoreAccessory(score: number) {
  const color =
    score >= 75
      ? Color.Green
      : score >= 50
        ? Color.Yellow
        : Color.SecondaryText;
  return { tag: { value: `${score}%`, color }, tooltip: "Relevance" };
}

function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

// ── Debounce hook ─────────────────────────────────────────────────────────────

function useDebouncedValue<T>(value: T, delayMs: number): T {
  const [debounced, setDebounced] = useState(value);
  useEffect(() => {
    const timer = setTimeout(() => setDebounced(value), delayMs);
    return () => clearTimeout(timer);
  }, [value, delayMs]);
  return debounced;
}

// ── Search Result Item ────────────────────────────────────────────────────────

function ResultItem({ result }: { result: SearchResult }) {
  const icon = TYPE_ICONS[result.fileType] ?? Icon.Folder;
  const modifiedDate = result.modified
    ? new Date(result.modified).toLocaleDateString()
    : "";

  const detail = `
### ${result.fileName}

| | |
|---|---|
| **Type** | ${result.fileType} |
| **Score** | ${result.score}% |
| **Size** | ${formatSize(result.sizeBytes)} |
| **Modified** | ${modifiedDate} |
| **Path** | \`${result.filePath.replace(/\\/g, "/")}\` |
`;

  return (
    <List.Item
      icon={{ value: icon, tooltip: result.fileType }}
      title={result.fileName}
      subtitle={result.filePath
        .replace(/\\/g, "/")
        .split("/")
        .slice(-3, -1)
        .join("/")}
      accessories={[
        typeTag(result.fileType),
        scoreAccessory(result.score),
        { text: formatSize(result.sizeBytes) },
        {
          date: result.modified ? new Date(result.modified) : undefined,
          tooltip: "Last modified",
        },
      ]}
      detail={<List.Item.Detail markdown={detail} />}
      actions={
        <ActionPanel>
          <ActionPanel.Section title="Open">
            <Action.Open
              title="Open File"
              target={result.filePath}
              icon={Icon.Document}
            />
            <Action.ShowInFinder path={result.filePath} />
            <Action.OpenWith path={result.filePath} />
          </ActionPanel.Section>
          <ActionPanel.Section title="Copy">
            <Action.CopyToClipboard
              title="Copy File Path"
              content={result.filePath}
              shortcut={{ modifiers: ["cmd", "shift"], key: "c" }}
            />
            <Action.CopyToClipboard
              title="Copy File Name"
              content={result.fileName}
            />
          </ActionPanel.Section>
        </ActionPanel>
      }
    />
  );
}

// ── Main Search Command ───────────────────────────────────────────────────────

export default function SearchCommand() {
  const { push } = useNavigation();
  const [query, setQuery] = useState("");
  const [activeFilter, setActiveFilter] = useState<string>("all");
  const [showDetail, setShowDetail] = useState(false);

  const debouncedQuery = useDebouncedValue(query, 200);

  const { data: indexedCount } = useCachedPromise(getIndexedCount, [], {
    keepPreviousData: true,
  });

  const { data: results, isLoading } = useCachedPromise(
    async (q: string, filter: string) => {
      if (!q.trim()) return [];
      return await searchDesktop(q.trim(), undefined, 30, filter);
    },
    [debouncedQuery, activeFilter],
    {
      keepPreviousData: true,
      onError: (err) => {
        showToast({
          style: Toast.Style.Failure,
          title: "Search failed",
          message: err.message,
        });
      },
    },
  );

  const handleSearchTextChange = useCallback((text: string) => {
    setQuery(text);
  }, []);

  const filtered = results ?? [];

  const hasResults = filtered.length > 0;
  const notIndexed = (indexedCount ?? 0) === 0;
  const isSearching = isLoading && debouncedQuery.trim().length >= 1;
  const hasQuery = debouncedQuery.trim().length >= 1;

  return (
    <List
      isLoading={isSearching}
      isShowingDetail={showDetail && hasResults}
      onSearchTextChange={handleSearchTextChange}
      throttle
      searchBarPlaceholder={
        notIndexed
          ? "Not indexed yet — run 'Index' first"
          : `Search ${indexedCount} files semantically…`
      }
      searchBarAccessory={
        <List.Dropdown
          tooltip="Filter by file type"
          value={activeFilter}
          onChange={setActiveFilter}
        >
          <List.Dropdown.Item title="All Types" value="all" icon={Icon.List} />
          <List.Dropdown.Item title="Images" value="image" icon={Icon.Image} />
          <List.Dropdown.Item title="Audio" value="audio" icon={Icon.Music} />
          <List.Dropdown.Item title="PDFs" value="pdf" icon={Icon.Document} />
          <List.Dropdown.Item title="Text" value="text" icon={Icon.Text} />
          <List.Dropdown.Item title="Videos" value="video" icon={Icon.Video} />
          <List.Dropdown.Item title="Code" value="code" icon={Icon.Code} />
        </List.Dropdown>
      }
      actions={
        <ActionPanel>
          <Action
            title="Search by Image"
            icon={Icon.Image}
            onAction={() => push(<ImageSearchCommand />)}
            shortcut={{ modifiers: ["cmd"], key: "i" }}
          />
          <Action
            title={showDetail ? "Hide Detail Panel" : "Show Detail Panel"}
            icon={showDetail ? Icon.EyeDisabled : Icon.Eye}
            onAction={() => setShowDetail((v) => !v)}
            shortcut={{ modifiers: ["cmd"], key: "d" }}
          />
          <Action
            title="Open Preferences"
            icon={Icon.Gear}
            onAction={openExtensionPreferences}
          />
        </ActionPanel>
      }
    >
      {/* Empty state — no query */}
      {!hasQuery && !isLoading && (
        <List.EmptyView
          icon={Icon.MagnifyingGlass}
          title={
            notIndexed ? "Index your folder first" : "Start typing to search"
          }
          description={
            notIndexed
              ? "Run the 'Index Folder' command to build your search index."
              : `Semantically search ${indexedCount} files — just type your query`
          }
        />
      )}

      {/* Searching state */}
      {hasQuery && isLoading && !hasResults && (
        <List.EmptyView
          icon={Icon.Binoculars}
          title="Searching..."
          description={`Looking for "${debouncedQuery}"...`}
        />
      )}

      {/* No results state */}
      {hasQuery && !isLoading && !hasResults && (
        <List.EmptyView
          icon={Icon.XMarkCircle}
          title="No results found"
          description={`Nothing matched "${debouncedQuery}"`}
        />
      )}

      {hasResults && (
        <List.Section
          title={`${filtered.length} result${filtered.length !== 1 ? "s" : ""}`}
          subtitle={debouncedQuery}
        >
          {filtered.map((r) => (
            <ResultItem key={r.filePath} result={r} />
          ))}
        </List.Section>
      )}
    </List>
  );
}
