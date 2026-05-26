import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import {
  CallToolRequestSchema,
  ListToolsRequestSchema,
} from "@modelcontextprotocol/sdk/types.js";
import { OpenAI } from "openai";
import glob from "fast-glob";
import fs from "fs/promises";
import path from "path";
import dotenv from "dotenv";

dotenv.config();

const openai = new OpenAI({
  apiKey: process.env.OPENAI_API_KEY || "dummy", 
});

const server = new Server(
  {
    name: "semantic-search-mcp",
    version: "1.0.0",
  },
  {
    capabilities: {
      tools: {},
    },
  }
);

function cosineSimilarity(vecA, vecB) {
  let dotProduct = 0.0;
  let normA = 0.0;
  let normB = 0.0;
  for (let i = 0; i < vecA.length; i++) {
    dotProduct += vecA[i] * vecB[i];
    normA += Math.pow(vecA[i], 2);
    normB += Math.pow(vecB[i], 2);
  }
  if (normA === 0 || normB === 0) return 0;
  return dotProduct / (Math.sqrt(normA) * Math.sqrt(normB));
}

server.setRequestHandler(ListToolsRequestSchema, async () => {
  return {
    tools: [
      {
        name: "search_codebase",
        description: "Performs a semantic search on local code files using OpenAI embeddings.",
        inputSchema: {
          type: "object",
          properties: {
            query: {
              type: "string",
              description: "The search query to find relevant code.",
            },
            directory: {
              type: "string",
              description: "Absolute path to the directory to search (default: current working directory).",
            },
            pattern: {
              type: "string",
              description: "Glob pattern for files to search (default: '**/*.{js,ts,jsx,tsx}').",
            }
          },
          required: ["query"],
        },
      },
    ],
  };
});

server.setRequestHandler(CallToolRequestSchema, async (request) => {
  if (request.params.name !== "search_codebase") {
    throw new Error(`Unknown tool: ${request.params.name}`);
  }

  if (!process.env.OPENAI_API_KEY) {
    return {
      content: [{ type: "text", text: "Error: OPENAI_API_KEY environment variable is missing." }],
      isError: true,
    };
  }

  const { query, directory = process.cwd(), pattern = "**/*.{js,ts,jsx,tsx}" } = request.params.arguments;
  
  try {
    const files = await glob(pattern, { cwd: directory, ignore: ["node_modules/**", "dist/**", ".git/**"] });
    if (files.length === 0) {
      return { content: [{ type: "text", text: "No files found matching the pattern." }] };
    }

    const documents = [];
    for (const file of files) {
      const fullPath = path.join(directory, file);
      const content = await fs.readFile(fullPath, "utf-8");
      const chunks = content.match(/[\s\S]{1,1000}/g) || [];
      chunks.forEach((chunk, i) => {
        documents.push({
          id: `${file}_chunk_${i}`,
          file,
          text: chunk,
        });
      });
    }

    const maxDocs = documents.slice(0, 20);
    if (maxDocs.length === 0) {
      return { content: [{ type: "text", text: "No content found in files." }] };
    }

    const queryResponse = await openai.embeddings.create({
      model: "text-embedding-3-small",
      input: query,
    });
    const queryEmbedding = queryResponse.data[0].embedding;

    const docInputs = maxDocs.map(d => d.text);
    const docResponse = await openai.embeddings.create({
      model: "text-embedding-3-small",
      input: docInputs,
    });

    const results = maxDocs.map((doc, i) => {
      const sim = cosineSimilarity(queryEmbedding, docResponse.data[i].embedding);
      return { ...doc, similarity: sim };
    });

    results.sort((a, b) => b.similarity - a.similarity);
    const topResults = results.slice(0, 5);

    let responseText = \`Top results for "\${query}":\n\n\`;
    for (const r of topResults) {
      responseText += \`File: \${r.file}\nSimilarity: \${r.similarity.toFixed(4)}\nSnippet:\n\${r.text}\n\n\`;
    }

    return {
      content: [{ type: "text", text: responseText }],
    };
  } catch (error) {
    return {
      content: [{ type: "text", text: \`Error during semantic search: \${error.message}\` }],
      isError: true,
    };
  }
});

async function run() {
  const transport = new StdioServerTransport();
  await server.connect(transport);
  console.error("Semantic Search MCP Server running on stdio");
}

run().catch(console.error);
