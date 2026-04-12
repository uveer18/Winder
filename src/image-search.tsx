import {
  List,
  ActionPanel,
  Action,
  Icon,
  Color,
  showToast,
  Toast,
  Form,
  useNavigation,
} from "@raycast/api";
import { useState } from "react";
import { useCachedPromise } from "@raycast/utils";
import { searchDesktop, SearchResult, FileType, TYPE_ICONS } from "./lib/core";

const TYPE_TINT: Record<FileType, Color> = {
  image: Color.Magenta,
  audio: Color.Yellow,
  pdf: Color.Orange,
  text: Color.Blue,
  video: Color.Purple,
  code: Color.Green,
};

function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function ResultItem({ result }: { result: SearchResult }) {
  return (
    <List.Item
      icon={TYPE_ICONS[result.fileType] ?? Icon.Folder}
      title={result.fileName}
      subtitle={result.filePath
        .replace(/\\/g, "/")
        .split("/")
        .slice(0, -1)
        .join("/")}
      accessories={[
        {
          value: { text: result.fileType, color: TYPE_TINT[result.fileType] },
          tooltip: "Type",
        },
        {
          value: {
            text: `${result.score}%`,
            color:
              result.score >= 75
                ? Color.Green
                : result.score >= 50
                  ? Color.Yellow
                  : Color.SecondaryText,
          },
          tooltip: "Relevance",
        },
        { text: formatSize(result.sizeBytes) },
      ]}
      actions={
        <ActionPanel>
          <Action.Open
            title="Open File"
            target={result.filePath}
            icon={Icon.Document}
          />
          <Action.ShowInFinder path={result.filePath} />
          <Action.CopyToClipboard title="Copy Path" content={result.filePath} />
        </ActionPanel>
      }
    />
  );
}

// ── Image path picker form ────────────────────────────────────────────────────

function ImagePickerForm({
  onSubmit,
}: {
  onSubmit: (imagePath: string) => void;
}) {
  return (
    <Form
      actions={
        <ActionPanel>
          <Action.SubmitForm
            title="Search by This Image"
            icon={Icon.MagnifyingGlass}
            onSubmit={({ path }) => {
              if (path?.length) onSubmit(path[0]);
            }}
          />
        </ActionPanel>
      }
    >
      <Form.FilePicker
        id="path"
        title="Query Image"
        allowMultipleSelection={false}
        info="Pick an image to find visually similar files on your Desktop"
      />
    </Form>
  );
}

// ── Image Search View ─────────────────────────────────────────────────────────

export default function ImageSearchCommand() {
  const { pop } = useNavigation();
  const [queryImagePath, setQueryImagePath] = useState<string | null>(null);

  const { data: results, isLoading } = useCachedPromise(
    async (imgPath: string | null) => {
      if (!imgPath) return [];
      return await searchDesktop(undefined, imgPath, 20);
    },
    [queryImagePath],
    {
      keepPreviousData: true,
      onError: (err) => {
        showToast({
          style: Toast.Style.Failure,
          title: "Image search failed",
          message: err.message,
        });
      },
    },
  );

  if (!queryImagePath) {
    return <ImagePickerForm onSubmit={setQueryImagePath} />;
  }

  const imageName = queryImagePath.split(/[/\\]/).pop() ?? queryImagePath;

  return (
    <List
      isLoading={isLoading}
      navigationTitle={`Image Search: ${imageName}`}
      searchBarPlaceholder="Filter results…"
      actions={
        <ActionPanel>
          <Action
            title="Change Query Image"
            icon={Icon.Image}
            onAction={() => setQueryImagePath(null)}
          />
          <Action
            title="Back to Text Search"
            icon={Icon.ArrowLeft}
            onAction={pop}
          />
        </ActionPanel>
      }
    >
      {!isLoading && (!results || results.length === 0) && (
        <List.EmptyView
          icon={Icon.Image}
          title="No similar files found"
          description="Try a different image."
        />
      )}

      {results && results.length > 0 && (
        <List.Section
          title={`${results.length} visually similar files to "${imageName}"`}
        >
          {results.map((r) => (
            <ResultItem key={r.filePath} result={r} />
          ))}
        </List.Section>
      )}
    </List>
  );
}
