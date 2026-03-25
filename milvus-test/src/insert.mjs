import 'dotenv/config';
import { MilvusClient } from '@zilliz/milvus2-sdk-node';
import { createArkMultimodalEmbeddingsFromEnv } from './lib/ark-multimodal-embeddings.mjs';
import {
  COLLECTION_NAME,
  DIARY_ENTRIES,
  buildDiaryRows,
  ensureDiaryCollection,
} from './lib/diary-insert.mjs';

const embeddings = createArkMultimodalEmbeddingsFromEnv();

const client = new MilvusClient({
  address: 'localhost:19530',
});

async function main() {
  try {
    console.log('Connecting to Milvus...');
    await client.connectPromise;
    console.log('✓ Connected\n');

    console.log('\nInserting diary entries...');
    console.log('Generating embeddings...');
    const { data: diaryData, vectorDim } = await buildDiaryRows({
      diaryEntries: DIARY_ENTRIES,
      embeddings,
    });

    console.log(`Resolved embedding dimension: ${vectorDim}`);

    console.log('\nEnsuring collection...');
    const collectionState = await ensureDiaryCollection({
      client,
      collectionName: COLLECTION_NAME,
      vectorDim,
    });
    if (collectionState.created) {
      console.log('Collection created');
    } else if (collectionState.recreated) {
      console.log('Collection recreated to match the current embedding dimension');
    } else {
      console.log('Collection already matches the current embedding dimension');
    }

    const insertResult = await client.upsert({
      collection_name: COLLECTION_NAME,
      data: diaryData,
    });
    await client.flushSync({
      collection_names: [COLLECTION_NAME],
    });
    console.log(`✓ Upserted ${insertResult.upsert_cnt ?? diaryData.length} records\n`);
  } catch (error) {
    console.error('Error:', error.message);
    process.exitCode = 1;
  }
}

main();
