import {
  List,
  ActionPanel,
  Action,
  Icon,
  Color,
  showToast,
  Toast,
  confirmAlert,
  Alert,
  openExtensionPreferences,
} from "@raycast/api";
import { useState } from "react";
import { useCachedPromise } from "@raycast/utils";
import {
  indexDesktop,
  getIndexedCount,
  getDesktopPath,
  IndexProgress,
  IndexSummary,
  getFileMeta,
} from "./lib/core";

// ── Status badge helper ───────────────────────────────────────────────────────

function statusTag(text: string, color: Color) {
  // Pad with figure spaces (\u2007) so all badges have a consistent ~6 character width
  const target = 6;
  const missing = Math.max(0, target - text.length);
  const pre = "\u2007".repeat(Math.floor(missing / 2));
  const post = "\u2007".repeat(Math.ceil(missing / 2));

  return { tag: { value: `${pre}${text}${post}`, color }, tooltip: text };
}

function truncateFileName(name: string, maxLen = 35): string {
  if (name.length <= maxLen) return name;
  const ext = name.includes(".") ? name.slice(name.lastIndexOf(".")) : "";
  const stem = name.slice(0, name.length - ext.length);
  const keep = maxLen - ext.length - 1; // 1 for ellipsis
  if (keep <= 3) return name.slice(0, maxLen - 1) + "…";
  return stem.slice(0, keep) + "…" + ext;
}

function formatBytes(bytes: number) {
  if (bytes === 0) return "0 B";
  const k = 1024,
    sizes = ["B", "KB", "MB", "GB", "TB"];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + " " + sizes[i];
}

// ── File List View ────────────────────────────────────────────────────────────

function FileListItem({ filePath, icon }: { filePath: string; icon?: Icon }) {
  const meta = getFileMeta(filePath);
  return (
    <List.Item
      title={meta.name}
      subtitle={meta.path}
      icon={icon || Icon.Document}
      accessories={[
        { date: new Date(meta.date), tooltip: meta.date },
        { text: formatBytes(meta.size), tooltip: "File Size" },
      ]}
    />
  );
}

function FileListView({
  title,
  files,
  icon,
}: {
  title: string;
  files: string[];
  icon?: Icon;
}) {
  return (
    <List navigationTitle={title}>
      {files.length === 0 ? (
        <List.EmptyView title="No files" icon={icon} />
      ) : null}
      {files.map((f, i) => (
        <FileListItem key={i} filePath={f} icon={icon} />
      ))}
    </List>
  );
}

// ── Index Command ─────────────────────────────────────────────────────────────

export default function IndexCommand() {
  const [isIndexing, setIsIndexing] = useState(false);
  const [progress, setProgress] = useState<IndexProgress | null>(null);
  const [summary, setSummary] = useState<IndexSummary | null>(null);

  const { data: indexedCount, revalidate } = useCachedPromise(
    getIndexedCount,
    [],
    {
      keepPreviousData: true,
    },
  );

  const folderPath = getDesktopPath();
  const folderName =
    folderPath.replace(/\\/g, "/").split("/").pop() || folderPath;

  async function runIndex(forceReindex = false) {
    setIsIndexing(true);
    setProgress(null);
    setSummary(null);

    const toast = await showToast({
      style: Toast.Style.Animated,
      title: "Indexing…",
      message: "Starting…",
    });

    try {
      const result = await indexDesktop((p) => {
        setProgress({ ...p });
        toast.message = `${p.current}/${p.total} — ${p.currentFile}`;
      }, forceReindex);

      setSummary(result);
      toast.style = Toast.Style.Success;
      toast.title = "Indexing complete";
      toast.message = `${result.indexed} indexed, ${result.skipped} unchanged, ${result.failed} failed`;
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : String(err);
      toast.style = Toast.Style.Failure;
      toast.title = "Indexing failed";
      toast.message = message;
    } finally {
      setIsIndexing(false);
      revalidate();
    }
  }

  async function handleForceReindex() {
    const ok = await confirmAlert({
      title: "Re-index Everything?",
      message:
        "This will re-embed all files from scratch. It may take a while and will use Gemini API credits.",
      primaryAction: {
        title: "Re-index All",
        style: Alert.ActionStyle.Destructive,
      },
    });
    if (ok) runIndex(true);
  }

  // Progress bar — compact, right-aligned style
  const progressPct = progress
    ? Math.round((progress.current / Math.max(progress.total, 1)) * 100)
    : 0;
  const barLen = 15;
  const barFilled = Math.round((progressPct / 100) * barLen);
  const bar = "█".repeat(barFilled) + "░".repeat(barLen - barFilled);

  return (
    <List
      isLoading={isIndexing}
      navigationTitle="Index"
      actions={
        <ActionPanel>
          {!isIndexing && (
            <>
              <Action
                title="Start Indexing"
                icon={Icon.ArrowClockwise}
                onAction={() => runIndex(false)}
                shortcut={{ modifiers: [], key: "return" }}
              />
              <Action
                title="Force Re-Index All Files"
                icon={Icon.Trash}
                style={Action.Style.Destructive}
                onAction={handleForceReindex}
                shortcut={{ modifiers: ["cmd", "shift"], key: "r" }}
              />
              <Action
                title="Change Folder"
                icon={Icon.Folder}
                onAction={openExtensionPreferences}
                shortcut={{ modifiers: ["cmd"], key: "f" }}
              />
            </>
          )}
        </ActionPanel>
      }
    >
      {/* Folder path */}
      <List.Section title="Folder">
        <List.Item
          icon={Icon.Folder}
          title={folderName}
          subtitle={folderPath}
          accessories={[{ tag: { value: "Target", color: Color.Blue } }]}
          actions={
            <ActionPanel>
              <Action
                title="Change Folder"
                icon={Icon.Folder}
                onAction={openExtensionPreferences}
              />
              {!isIndexing && (
                <Action
                  title="Start Indexing"
                  icon={Icon.ArrowClockwise}
                  onAction={() => runIndex(false)}
                />
              )}
            </ActionPanel>
          }
        />
      </List.Section>

      {/* Current index status */}
      <List.Section title="Status">
        <List.Item
          icon={indexedCount ? Icon.CheckCircle : Icon.XMarkCircle}
          title={indexedCount ? `${indexedCount} indexed` : "Empty"}
          subtitle={indexedCount ? "Ready to search" : "Press Enter to begin"}
          accessories={[
            statusTag(
              indexedCount ? "Ready" : "Empty",
              indexedCount ? Color.Green : Color.SecondaryText,
            ),
          ]}
          actions={
            <ActionPanel>
              {!isIndexing && (
                <>
                  <Action
                    title="Start Indexing"
                    icon={Icon.ArrowClockwise}
                    onAction={() => runIndex(false)}
                  />
                  <Action
                    title="Force Re-Index All Files"
                    icon={Icon.Trash}
                    style={Action.Style.Destructive}
                    onAction={handleForceReindex}
                  />
                  <Action
                    title="Change Folder"
                    icon={Icon.Folder}
                    onAction={openExtensionPreferences}
                  />
                </>
              )}
            </ActionPanel>
          }
        />
      </List.Section>

      {/* Live progress */}
      {isIndexing && progress && (
        <List.Section title="Progress">
          <List.Item
            icon={Icon.CircleProgress}
            title={truncateFileName(progress.currentFile, 35)}
            subtitle={progress.currentFile.length > 35 ? progress.currentFile : undefined}
            accessories={[
              { tag: { value: `${progressPct}%`, color: progressPct >= 100 ? Color.Green : Color.Blue }, tooltip: "Progress" },
              { text: bar, tooltip: `${progressPct}% complete` },
              { text: `${progress.current}/${progress.total}`, tooltip: "Files processed" },
            ]}
          />
          <List.Item
            icon={Icon.Plus}
            title={String(progress.indexed)}
            subtitle="indexed"
            accessories={[statusTag("New", Color.Green)]}
          />
          <List.Item
            icon={Icon.ArrowRight}
            title={String(progress.skipped)}
            subtitle="unchanged"
            accessories={[statusTag("Skip", Color.SecondaryText)]}
          />
          {progress.failed > 0 && (
            <List.Item
              icon={Icon.Warning}
              title={String(progress.failed)}
              subtitle="failed"
              accessories={[statusTag("Error", Color.Red)]}
            />
          )}
        </List.Section>
      )}

      {/* Summary after completion */}
      {summary && !isIndexing && (
        <List.Section title="Last Run">
          <List.Item
            icon={Icon.Plus}
            title={String(summary.indexed)}
            subtitle="indexed"
            accessories={[statusTag("New", Color.Green)]}
            actions={
              <ActionPanel>
                <Action.Push
                  title="View Indexed Files"
                  icon={Icon.List}
                  target={
                    <FileListView
                      title="Indexed Files"
                      files={summary.indexedFiles}
                      icon={Icon.Plus}
                    />
                  }
                />
              </ActionPanel>
            }
          />
          <List.Item
            icon={Icon.ArrowRight}
            title={String(summary.skipped)}
            subtitle="unchanged"
            accessories={[statusTag("Skip", Color.SecondaryText)]}
            actions={
              <ActionPanel>
                <Action.Push
                  title="View Skipped Files"
                  icon={Icon.List}
                  target={
                    <FileListView
                      title="Skipped Files"
                      files={summary.skippedFiles}
                      icon={Icon.ArrowRight}
                    />
                  }
                />
              </ActionPanel>
            }
          />
          {summary.failed > 0 && (
            <List.Item
              icon={Icon.Warning}
              title={String(summary.failed)}
              subtitle="failed"
              accessories={[statusTag("Error", Color.Red)]}
              actions={
                <ActionPanel>
                  <Action.Push
                    title="View Failed Files"
                    icon={Icon.List}
                    target={
                      <FileListView
                        title="Failed Files"
                        files={summary.failedFiles}
                        icon={Icon.Warning}
                      />
                    }
                  />
                </ActionPanel>
              }
            />
          )}
          <List.Item
            icon={Icon.List}
            title={String(summary.total)}
            subtitle="total scanned"
          />
        </List.Section>
      )}

      {/* Instructions */}
      {!isIndexing && !progress && (
        <List.Section title="Guide">
          <List.Item
            icon={Icon.ArrowClockwise}
            title="Index"
            subtitle="Press Enter — only new/changed files are processed"
          />
          <List.Item
            icon={Icon.Clock}
            title="Incremental"
            subtitle="Unchanged files are skipped automatically"
          />
          <List.Item
            icon={Icon.Globe}
            title="Media"
            subtitle="Videos and audio are uploaded to Google API"
          />
          <List.Item
            icon={Icon.Redo}
            title="Re-index"
            subtitle="Cmd+Shift+R to rebuild from scratch"
          />
        </List.Section>
      )}
    </List>
  );
}
