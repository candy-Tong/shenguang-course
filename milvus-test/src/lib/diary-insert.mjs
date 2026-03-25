import { DataType, MetricType, IndexType } from "@zilliz/milvus2-sdk-node";

export const COLLECTION_NAME = "ai_diary";

export const DIARY_ENTRIES = [
  {
    id: "diary_001",
    content: "今天天气很好，去公园散步了，心情愉快。看到了很多花开了，春天真美好。",
    date: "2026-01-10",
    mood: "happy",
    tags: ["生活", "散步"],
  },
  {
    id: "diary_002",
    content:
      "今天工作很忙，完成了一个重要的项目里程碑。团队合作很愉快，感觉很有成就感。",
    date: "2026-01-11",
    mood: "excited",
    tags: ["工作", "成就"],
  },
  {
    id: "diary_003",
    content: "周末和朋友去爬山，天气很好，心情也很放松。享受大自然的感觉真好。",
    date: "2026-01-12",
    mood: "relaxed",
    tags: ["户外", "朋友"],
  },
  {
    id: "diary_004",
    content: "今天学习了 Milvus 向量数据库，感觉很有意思。向量搜索技术真的很强大。",
    date: "2026-01-12",
    mood: "curious",
    tags: ["学习", "技术"],
  },
  {
    id: "diary_005",
    content: "晚上做了一顿丰盛的晚餐，尝试了新菜谱。家人都说很好吃，很有成就感。",
    date: "2026-01-13",
    mood: "proud",
    tags: ["美食", "家庭"],
  },
];

export function inferVectorDimension(vector) {
  if (!Array.isArray(vector) || vector.length === 0) {
    throw new Error("Embedding vector is empty or invalid.");
  }

  return vector.length;
}

export function resolveExistingVectorDimension(describeCollectionResult) {
  const vectorField = describeCollectionResult?.schema?.fields?.find(
    (field) => field.name === "vector",
  );
  const dim = Number(vectorField?.dim);

  if (!Number.isFinite(dim) || dim <= 0) {
    throw new Error("Unable to determine the existing vector dimension for ai_diary.");
  }

  return dim;
}

export function resolveRowCount(statsResult) {
  const rowCount = Number(statsResult?.data?.row_count ?? statsResult?.stats?.find?.(
    (item) => item.key === "row_count",
  )?.value);

  return Number.isFinite(rowCount) ? rowCount : 0;
}

export async function buildDiaryRows({ diaryEntries = DIARY_ENTRIES, embeddings }) {
  const data = await Promise.all(
    diaryEntries.map(async (entry) => ({
      ...entry,
      vector: await embeddings.embedQuery(entry.content),
    })),
  );

  return {
    data,
    vectorDim: inferVectorDimension(data[0]?.vector),
  };
}

async function createDiaryCollection({ client, collectionName, vectorDim }) {
  await client.createCollection({
    collection_name: collectionName,
    fields: [
      {
        name: "id",
        data_type: DataType.VarChar,
        max_length: 50,
        is_primary_key: true,
      },
      { name: "vector", data_type: DataType.FloatVector, dim: vectorDim },
      { name: "content", data_type: DataType.VarChar, max_length: 5000 },
      { name: "date", data_type: DataType.VarChar, max_length: 50 },
      { name: "mood", data_type: DataType.VarChar, max_length: 50 },
      {
        name: "tags",
        data_type: DataType.Array,
        element_type: DataType.VarChar,
        max_capacity: 10,
        max_length: 50,
      },
    ],
  });

  await client.createIndex({
    collection_name: collectionName,
    field_name: "vector",
    index_type: IndexType.IVF_FLAT,
    metric_type: MetricType.COSINE,
    params: { nlist: 1024 },
  });
}

export async function ensureDiaryCollection({
  client,
  collectionName = COLLECTION_NAME,
  vectorDim,
}) {
  const hasCollection = await client.hasCollection({
    collection_name: collectionName,
  });

  if (!hasCollection.value) {
    await createDiaryCollection({ client, collectionName, vectorDim });
    await client.loadCollection({ collection_name: collectionName });
    return { recreated: false, created: true };
  }

  const description = await client.describeCollection({
    collection_name: collectionName,
  });
  const existingVectorDim = resolveExistingVectorDimension(description);

  if (existingVectorDim !== vectorDim) {
    const stats = await client.getCollectionStatistics({
      collection_name: collectionName,
    });
    const rowCount = resolveRowCount(stats);

    if (rowCount !== 0) {
      throw new Error(
        `Collection ${collectionName} expects ${existingVectorDim}-dim vectors, but the current embeddings model returns ${vectorDim}-dim vectors.`,
      );
    }

    await client.dropCollection({ collection_name: collectionName });
    await createDiaryCollection({ client, collectionName, vectorDim });
    await client.loadCollection({ collection_name: collectionName });
    return { recreated: true, created: false };
  }

  await client.loadCollection({ collection_name: collectionName });
  return { recreated: false, created: false };
}
