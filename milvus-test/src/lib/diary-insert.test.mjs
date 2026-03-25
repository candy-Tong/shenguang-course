import test from "node:test";
import assert from "node:assert/strict";

import {
  buildDiaryRows,
  inferVectorDimension,
  resolveExistingVectorDimension,
} from "./diary-insert.mjs";

test("inferVectorDimension returns the vector length", () => {
  assert.equal(inferVectorDimension([1, 2, 3]), 3);
});

test("resolveExistingVectorDimension reads the vector field dim from describeCollection", () => {
  const describeCollectionResult = {
    schema: {
      fields: [
        { name: "id" },
        {
          name: "vector",
          dim: "2048",
        },
      ],
    },
  };

  assert.equal(resolveExistingVectorDimension(describeCollectionResult), 2048);
});

test("buildDiaryRows attaches embeddings and infers vector dimension", async () => {
  const rows = await buildDiaryRows({
    diaryEntries: [
      {
        id: "diary_001",
        content: "alpha",
      },
      {
        id: "diary_002",
        content: "beta",
      },
    ],
    embeddings: {
      async embedQuery(text) {
        return [text.length, 99];
      },
    },
  });

  assert.equal(rows.vectorDim, 2);
  assert.deepEqual(rows.data, [
    {
      id: "diary_001",
      content: "alpha",
      vector: [5, 99],
    },
    {
      id: "diary_002",
      content: "beta",
      vector: [4, 99],
    },
  ]);
});
