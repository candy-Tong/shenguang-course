import test from "node:test";
import assert from "node:assert/strict";

import {
  ArkMultimodalEmbeddings,
  resolveArkMultimodalEmbeddingConfig,
} from "./ark-multimodal-embeddings.mjs";

test("embedQuery sends text input to the multimodal embeddings endpoint", async () => {
  const calls = [];
  const embeddings = new ArkMultimodalEmbeddings({
    apiKey: "test-key",
    model: "doubao-embedding-vision-250615",
    fetch: async (url, init) => {
      calls.push({ url, init });
      return {
        ok: true,
        async json() {
          return {
            data: {
              embedding: [0.1, 0.2, 0.3],
            },
          };
        },
      };
    },
  });

  const result = await embeddings.embedQuery("hello world");

  assert.deepEqual(result, [0.1, 0.2, 0.3]);
  assert.equal(calls.length, 1);
  assert.equal(
    calls[0].url,
    "https://ark.cn-beijing.volces.com/api/v3/embeddings/multimodal",
  );

  const payload = JSON.parse(calls[0].init.body);
  assert.equal(payload.model, "doubao-embedding-vision-250615");
  assert.equal(payload.encoding_format, "float");
  assert.deepEqual(payload.input, [
    {
      type: "text",
      text: "hello world",
    },
  ]);
});

test("embedDocuments returns one embedding per text", async () => {
  const embeddings = new ArkMultimodalEmbeddings({
    apiKey: "test-key",
    model: "doubao-embedding-vision-250615",
    fetch: async (_url, init) => {
      const payload = JSON.parse(init.body);
      return {
        ok: true,
        async json() {
          return {
            data: {
              embedding: [payload.input[0].text.length],
            },
          };
        },
      };
    },
  });

  const result = await embeddings.embedDocuments(["a", "text"]);

  assert.deepEqual(result, [[1], [4]]);
});

test("embedQuery also supports list-style embedding payloads", async () => {
  const embeddings = new ArkMultimodalEmbeddings({
    apiKey: "test-key",
    model: "doubao-embedding-vision-250615",
    fetch: async () => ({
      ok: true,
      async json() {
        return {
          data: [
            {
              embedding: [0.4, 0.5],
            },
          ],
        };
      },
    }),
  });

  const result = await embeddings.embedQuery("hello");

  assert.deepEqual(result, [0.4, 0.5]);
});

test("resolveArkMultimodalEmbeddingConfig prefers embedding-specific env vars", () => {
  const config = resolveArkMultimodalEmbeddingConfig({
    EMBEDDINGS_API_KEY: "embedding-key",
    ARK_API_KEY: "ark-key",
    EMBEDDINGS_BASE_URL: "https://example.com",
    EMBEDDINGS_MODEL_NAME: "doubao-embedding-vision-250615",
  });

  assert.deepEqual(config, {
    apiKey: "embedding-key",
    baseURL: "https://example.com",
    modelName: "doubao-embedding-vision-250615",
  });
});
