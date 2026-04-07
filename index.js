import "dotenv/config";
import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { MistralAIEmbeddings } from "@langchain/mistralai";
import { Pinecone } from "@pinecone-database/pinecone";

// extract text from pdf file
const loader = new PDFLoader("./story.pdf");
const docs = await loader.load();
const extractedTextFromPdf = docs.map((doc) => doc.pageContent).join(" ");

// split the extracted text into small text chunks
const splitter = new RecursiveCharacterTextSplitter({
  chunkSize: 500,
  chunkOverlap: 0,
});
const textChunks = await splitter.splitText(extractedTextFromPdf);

// create AI Embedding model
const embeddings = new MistralAIEmbeddings({
  model: "mistral-embed",
  apiKey: process.env.MISTRAL_API_KEY,
});

// using AI Embedding model, perform Embedding for each splitted text chunk
const embeddedChunks = await Promise.all(
  textChunks.map(async (chunk) => {
    const embedding = await embeddings.embedQuery(chunk);
    return {
      text: chunk,
      embedding,
    };
  }),
);

// Initialize a Pinecone client with your API key
const pc = new Pinecone({ apiKey: process.env.PINECONE_API_KEY });
const index = pc.index("cohort-2-rag"); // created index name from pinecone

// create "records" (an Array of Objects) from embeddedChunks, each Object should contain { id:"", values:[], metadata:{} }
const records = embeddedChunks.map((chunk, i) => ({
  id: `doc-${i}`,
  values: chunk.embedding,
  metadata: {
    text: chunk.text,
  },
}));

// upsert the records to Pinecone (Vector store)
const response = await index.upsert({
  records,
});
// console.log("response :", response); // response : undefined (await index.upsert(), does not give any response)
