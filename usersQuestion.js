import "dotenv/config";
import { Pinecone } from "@pinecone-database/pinecone";
import { MistralAIEmbeddings } from "@langchain/mistralai";

// Initialize a Pinecone client with your API key
const pc = new Pinecone({ apiKey: process.env.PINECONE_API_KEY });
const index = pc.index("cohort-2-rag"); // created index name from pinecone

// create AI Embedding model
const embeddings = new MistralAIEmbeddings({
  model: "mistral-embed",
  apiKey: process.env.MISTRAL_API_KEY,
});

// using AI Embedding model, perform Embedding of User's Query (Question)
const usersQueryEmbedding = await embeddings.embedQuery(
  "How was the Internship experience ?",
);

// perform a Pinecone query to find the result which is similar to User's Query
const response = await index.query({
  vector: usersQueryEmbedding,
  topK: 2,
  includeMetadata: true,
});

console.log(JSON.stringify(response));
