const DEFAULT_BASE_URL = "https://ark.cn-beijing.volces.com";
const DEFAULT_MODEL = "doubao-embedding-vision-250615";
const MULTIMODAL_EMBEDDINGS_PATH = "/api/v3/embeddings/multimodal";

function trimString(value) {
  return typeof value === "string" ? value.trim() : "";
}

function buildEndpointURL(baseURL) {
  const normalizedBaseURL = trimString(baseURL) || DEFAULT_BASE_URL;
  return new URL(MULTIMODAL_EMBEDDINGS_PATH, normalizedBaseURL).toString();
}

async function parseError(response) {
  try {
    const payload = await response.json();
    return JSON.stringify(payload);
  } catch {
    return await response.text();
  }
}

function extractEmbedding(payload) {
  if (Array.isArray(payload?.data?.embedding)) {
    return payload.data.embedding;
  }

  if (Array.isArray(payload?.data?.[0]?.embedding)) {
    return payload.data[0].embedding;
  }

  return null;
}

export class ArkMultimodalEmbeddings {
  constructor({
    apiKey,
    model,
    baseURL,
    encodingFormat = "float",
    fetch: fetchImpl = globalThis.fetch,
  } = {}) {
    if (typeof fetchImpl !== "function") {
      throw new Error("fetch is required to call the ARK multimodal embeddings API.");
    }

    this.apiKey = trimString(apiKey);
    this.model = trimString(model) || DEFAULT_MODEL;
    this.endpointURL = buildEndpointURL(baseURL);
    this.encodingFormat = encodingFormat;
    this.fetch = fetchImpl;
  }

  async embedQuery(text) {
    const payload = await this.#request([
      {
        type: "text",
        text,
      },
    ]);

    const embedding = extractEmbedding(payload);
    if (!Array.isArray(embedding)) {
      throw new Error("ARK multimodal embeddings response did not include an embedding vector.");
    }

    return embedding;
  }

  async embedDocuments(texts) {
    return Promise.all(texts.map((text) => this.embedQuery(text)));
  }

  async #request(input) {
    const response = await this.fetch(this.endpointURL, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${this.apiKey}`,
      },
      body: JSON.stringify({
        model: this.model,
        encoding_format: this.encodingFormat,
        input,
      }),
    });

    if (!response.ok) {
      const details = await parseError(response);
      throw new Error(`ARK multimodal embeddings request failed: ${response.status} ${details}`);
    }

    return response.json();
  }
}

export function resolveArkMultimodalEmbeddingConfig(env = process.env) {
  return {
    apiKey:
      trimString(env.EMBEDDINGS_API_KEY) ||
      trimString(env.ARK_API_KEY) ||
      trimString(env.OPENAI_API_KEY),
    baseURL:
      trimString(env.EMBEDDINGS_BASE_URL) ||
      trimString(env.ARK_BASE_URL) ||
      trimString(env.OPENAI_BASE_URL) ||
      DEFAULT_BASE_URL,
    modelName:
      trimString(env.EMBEDDINGS_MODEL_NAME) ||
      trimString(env.ARK_EMBEDDINGS_MODEL_NAME) ||
      DEFAULT_MODEL,
  };
}

export function createArkMultimodalEmbeddings(config = {}) {
  return new ArkMultimodalEmbeddings(config);
}

export function createArkMultimodalEmbeddingsFromEnv(env = process.env) {
  const config = resolveArkMultimodalEmbeddingConfig(env);
  return createArkMultimodalEmbeddings({
    apiKey: config.apiKey,
    model: config.modelName,
    baseURL: config.baseURL,
  });
}
