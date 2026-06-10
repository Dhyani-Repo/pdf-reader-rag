import express, { Request, Response } from 'express';
import multer from 'multer';
import path from 'path';
import fs from 'fs';
import { PDFParse } from 'pdf-parse';
import ollama from 'ollama';
import { ChromaClient } from 'chromadb';

const app = express();
const PORT = process.env.PORT || 3000;

// Set up JSON body parsing
app.use(express.json());
// Serve static client files
app.use(express.static(path.join(__dirname, 'public')));

// Configure Multer for PDF uploads
const uploadDir = path.join(__dirname, '../uploads');
if (!fs.existsSync(uploadDir)) {
  fs.mkdirSync(uploadDir, { recursive: true });
}

const storage = multer.diskStorage({
  destination: (req, file, cb) => {
    cb(null, uploadDir);
  },
  filename: (req, file, cb) => {
    const cleanName = file.originalname.replace(/[^a-zA-Z0-9.]/g, '_');
    cb(null, `${Date.now()}-${cleanName}`);
  },
});

const upload = multer({
  storage: storage,
  fileFilter: (req, file, cb) => {
    if (file.mimetype === 'application/pdf') {
      cb(null, true);
    } else {
      cb(new Error('Only PDF files are allowed!'));
    }
  },
});

// Initialize ChromaDB Client
const chromaClient = new ChromaClient({ host: 'localhost', port: 8000 });
let collection: any = null;

// Initialize connection to ChromaDB
async function initChroma() {
  try {
    collection = await chromaClient.getOrCreateCollection({
      name: 'local_pdf_collection',
      embeddingFunction: null,
    });
    console.log('Successfully connected to ChromaDB!');
  } catch (error) {
    console.error('Error connecting to ChromaDB. Ensure Chroma is running in Docker on port 8000:', error);
  }
}
initChroma();

// Simple, robust text chunking helper
function chunkText(text: string, chunkSize = 600, chunkOverlap = 100): string[] {
  const chunks: string[] = [];
  // Clean up excessive whitespace
  const cleanText = text.replace(/\s+/g, ' ').replace(/\n+/g, ' ').trim();
  
  let index = 0;
  while (index < cleanText.length) {
    // Slice chunk
    const chunk = cleanText.substring(index, index + chunkSize);
    chunks.push(chunk);
    
    // Slide index forward by (chunkSize - chunkOverlap)
    index += (chunkSize - chunkOverlap);
    
    // Break if we've reached the end
    if (index >= cleanText.length || chunk.length < chunkSize) {
      break;
    }
  }
  return chunks;
}

/**
 * POST /api/upload
 * Handles uploading a PDF, extracting text, creating embeddings, and storing in ChromaDB.
 */
app.post('/api/upload', upload.single('pdf'), async (req: Request, res: Response): Promise<any> => {
  if (!req.file) {
    return res.status(400).json({ error: 'No file uploaded' });
  }

  const filePath = req.file.path;
  const originalName = req.file.originalname;
  const fileKey = req.file.filename;

  try {
    console.log(`Processing file: ${originalName}`);
    
    // 1. Read PDF text
    const fileBuffer = fs.readFileSync(filePath);
    const parser = new PDFParse({ data: fileBuffer });
    const pdfData = await parser.getText();
    const text = pdfData.text;
    await parser.destroy();

    if (!text || text.trim().length === 0) {
      throw new Error('PDF appears to have no extractable text content.');
    }

    // 2. Chunk text
    const textChunks = chunkText(text);
    console.log(`Extracted text. Created ${textChunks.length} chunks.`);

    // 3. Ensure Chroma is connected
    if (!collection) {
      await initChroma();
    }

    // 4. Generate embeddings and store in ChromaDB in batches of 10 to avoid memory/rate limit issues
    const batchSize = 10;
    for (let i = 0; i < textChunks.length; i += batchSize) {
      const batchChunks = textChunks.slice(i, i + batchSize);
      
      const ids = batchChunks.map((_, idx) => `${fileKey}-chunk-${i + idx}`);
      const metadatas = batchChunks.map(() => ({ source: fileKey, originalName }));
      
      // Calculate embeddings for the batch using Ollama
      const embeddings = await Promise.all(
        batchChunks.map(async (chunk) => {
          const embResponse = await ollama.embeddings({
            model: 'nomic-embed-text',
            prompt: chunk,
          });
          return embResponse.embedding;
        })
      );

      // Add to ChromaDB
      await collection.add({
        ids,
        embeddings,
        metadatas,
        documents: batchChunks,
      });
      
      console.log(`Ingested chunks ${i + 1} to ${Math.min(i + batchSize, textChunks.length)} / ${textChunks.length}`);
    }

    // Clean up local temp file
    fs.unlinkSync(filePath);

    res.json({
      message: 'PDF uploaded and indexed successfully!',
      fileKey: fileKey,
      fileName: originalName,
      chunksCount: textChunks.length,
    });
  } catch (error: any) {
    console.error('Error indexing PDF:', error);
    // Cleanup file in case of error
    if (fs.existsSync(filePath)) {
      fs.unlinkSync(filePath);
    }
    res.status(500).json({ error: error.message || 'Failed to process PDF' });
  }
});

/**
 * GET /api/query
 * Streams responses for questions using RAG (ChromaDB context + Ollama Qwen2.5).
 */
app.get('/api/query', async (req: Request, res: Response): Promise<any> => {
  const { question, fileKey } = req.query;

  if (!question || typeof question !== 'string') {
    return res.status(400).json({ error: 'Question parameter is required' });
  }

  try {
    // 1. Ensure Chroma is connected
    if (!collection) {
      await initChroma();
    }

    // 2. Generate embedding for user query
    const queryEmbResponse = await ollama.embeddings({
      model: 'nomic-embed-text',
      prompt: question,
    });
    const queryEmbedding = queryEmbResponse.embedding;

    // 3. Search ChromaDB
    const queryOptions: any = {
      queryEmbeddings: [queryEmbedding],
      nResults: 4,
    };

    // Filter by specific fileKey if provided
    if (fileKey && typeof fileKey === 'string' && fileKey !== 'all') {
      queryOptions.where = { source: fileKey };
    }

    const searchResults = await collection.query(queryOptions);

    // 4. Combine retrieved document chunks to form context
    const retrievedDocs = searchResults.documents[0] || [];
    const context = retrievedDocs.join('\n\n---\n\n');

    // If context is empty, warn client
    if (retrievedDocs.length === 0) {
      console.log('No context matching this query was found in ChromaDB.');
    }

    // Set headers for Server-Sent Events (SSE) streaming
    res.setHeader('Content-Type', 'text/event-stream');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Connection', 'keep-alive');

    // First event: Send retrieved context files so frontend can show them in side panel
    const sources = (searchResults.metadatas[0] || []).map((meta: any, idx: number) => ({
      text: retrievedDocs[idx],
      sourceName: meta?.originalName || 'Unknown source',
    }));
    
    res.write(`data: ${JSON.stringify({ type: 'sources', sources })}\n\n`);

    // 5. Query local LLM (qwen2.5:latest) with stream enabled
    const docName = sources[0]?.sourceName || 'the uploaded document';
    const prompt = `You are a helpful, precise local AI assistant answering questions about the document "${docName}". Use the following extracted context from the document to answer the user's question. If the answer cannot be found in the context, politely state that you don't know based on the provided document. Do not invent facts.

Context:
${context}

User Question: ${question}

Answer:`;

    const responseStream = await ollama.chat({
      model: 'qwen2.5:1.5b',
      messages: [{ role: 'user', content: prompt }],
      stream: true,
    });

    for await (const chunk of responseStream) {
      res.write(`data: ${JSON.stringify({ type: 'content', text: chunk.message.content })}\n\n`);
    }

    res.write('data: [DONE]\n\n');
    res.end();
  } catch (error: any) {
    console.error('Error executing RAG query:', error);
    res.write(`data: ${JSON.stringify({ type: 'error', error: error.message || 'Internal query error' })}\n\n`);
    res.end();
  }
});

app.listen(PORT, () => {
  console.log(`Server started on http://localhost:${PORT}`);
});
