// Generated from the frozen Phase 6 OpenAPI baseline. Do not edit by hand.
export const OPENAPI_SHA256 = "374b92759bc0fbe254a97f4c712531aa10dae23d0ecec968827644ec7089a9a3";
export interface Components {
  Abstained: { "corpus_fingerprint_sha256": string; "estimated_prompt_tokens": number | null; "index_id": string; "k": number; "mode": "bm25" | "dense" | "hybrid"; "model": string | null; "provider": string; "provider_called": boolean; "provider_ms": number | null; "reason": Components["AbstentionReason"]; "retrieved_count": number; "selected_count": number; "service_ms": number; "status"?: "abstain"; };
  AbstentionReason: "no_retrieved_evidence" | "no_evidence_within_token_budget" | "insufficient_evidence";
  AnswerCitation: { "chunk_id": string; "chunk_revision_sha256": string; "content_sha256": string; "doc_id": string; "document_revision_sha256": string | null; "evidence_id": string; "quote": string | null; "rank": number; "source": string | null; "text": string; "title": string | null; };
  AnswerRequest: { "k"?: number; "mode"?: "bm25" | "dense" | "hybrid"; "query": string; };
  Answered: { "answer": string; "citations": Array<Components["AnswerCitation"]>; "corpus_fingerprint_sha256": string; "estimated_prompt_tokens": number | null; "index_id": string; "k": number; "mode": "bm25" | "dense" | "hybrid"; "model": string | null; "provider": string; "provider_called": boolean; "provider_ms": number | null; "retrieved_count": number; "selected_count": number; "service_ms": number; "status"?: "answer"; };
  CompareRequest: { "k"?: number; "modes": Array<"bm25" | "dense" | "hybrid">; "query": string; };
  CompareResult: { "results": Array<Components["SearchResult"]>; };
  ErrorResponse: { "detail": string; };
  HTTPValidationError: { "detail"?: Array<Components["ValidationError"]>; [key: string]: unknown; };
  HealthResponse: { "service"?: "enterprise-hybrid-search"; "status"?: "ok"; };
  ReadinessResponse: { "ready"?: false; "reason": "lifespan_not_started" | "backend_not_configured" | "backend_initialization_failed"; };
  RetrievalReady: { "index_id": string; "rag_ready"?: boolean; "ready"?: true; "scope"?: "retrieval"; };
  SearchHit: { "chunk_id": string; "chunk_revision_sha256": string; "content_sha256": string; "doc_id": string; "document_revision_sha256": string | null; "rank": number; "source": string | null; "text": string; "title": string | null; };
  SearchRequest: { "k"?: number; "mode"?: "bm25" | "dense" | "hybrid"; "query": string; };
  SearchResult: { "corpus_fingerprint_sha256": string; "hits": Array<Components["SearchHit"]>; "index_id": string; "k": number; "mode": "bm25" | "dense" | "hybrid"; "rerank_ms": number; "retrieval_ms": number; "service_ms": number; };
  ValidationError: { "ctx"?: {  [key: string]: unknown; }; "input"?: unknown; "loc": Array<string | number>; "msg": string; "type": string; [key: string]: unknown; };
}
export interface Operations {
  "/health": { method: "GET"; request: undefined; responses: {
    200: Components["HealthResponse"];
    400: { "detail": string; [key: string]: unknown; };
    408: { "detail": string; [key: string]: unknown; };
    413: { "detail": string; [key: string]: unknown; };
    415: { "detail": string; [key: string]: unknown; };
  }; };
  "/ready": { method: "GET"; request: undefined; responses: {
    200: Components["RetrievalReady"];
    400: { "detail": string; [key: string]: unknown; };
    401: { "detail": string; [key: string]: unknown; };
    408: { "detail": string; [key: string]: unknown; };
    413: { "detail": string; [key: string]: unknown; };
    415: { "detail": string; [key: string]: unknown; };
    503: Components["ReadinessResponse"];
  }; };
  "/v1/answer": { method: "POST"; request: Components["AnswerRequest"]; responses: {
    200: Components["Answered"] | Components["Abstained"];
    400: { "detail": string; [key: string]: unknown; };
    401: { "detail": string; [key: string]: unknown; };
    408: { "detail": string; [key: string]: unknown; };
    413: Components["ErrorResponse"];
    415: { "detail": string; [key: string]: unknown; };
    422: Components["HTTPValidationError"];
    500: Components["ErrorResponse"];
    502: Components["ErrorResponse"];
    503: Components["ErrorResponse"];
    504: Components["ErrorResponse"];
  }; };
  "/v1/compare": { method: "POST"; request: Components["CompareRequest"]; responses: {
    200: Components["CompareResult"];
    400: { "detail": string; [key: string]: unknown; };
    401: { "detail": string; [key: string]: unknown; };
    408: { "detail": string; [key: string]: unknown; };
    413: { "detail": string; [key: string]: unknown; };
    415: { "detail": string; [key: string]: unknown; };
    422: Components["HTTPValidationError"];
    500: Components["ErrorResponse"];
    503: Components["ErrorResponse"];
    504: Components["ErrorResponse"];
  }; };
  "/v1/search": { method: "POST"; request: Components["SearchRequest"]; responses: {
    200: Components["SearchResult"];
    400: { "detail": string; [key: string]: unknown; };
    401: { "detail": string; [key: string]: unknown; };
    408: { "detail": string; [key: string]: unknown; };
    413: { "detail": string; [key: string]: unknown; };
    415: { "detail": string; [key: string]: unknown; };
    422: Components["HTTPValidationError"];
    500: Components["ErrorResponse"];
    503: Components["ErrorResponse"];
    504: Components["ErrorResponse"];
  }; };
}
export type ApiPath = keyof Operations;
export type RequestBody<P extends ApiPath> = Operations[P]["request"];
export type ResponseStatus<P extends ApiPath> = keyof Operations[P]["responses"];
export type ResponseBody<P extends ApiPath, S extends ResponseStatus<P>> = Operations[P]["responses"][S];
// Response status is optional in component schemas because Pydantic declares a default.
// The actual discriminated response must include the wire status.
export type WireAnswer = (Components["Answered"] & { status: "answer" }) | (Components["Abstained"] & { status: "abstain" });
export const schemas = {
  "Abstained": {
    "additionalProperties": false,
    "properties": {
      "corpus_fingerprint_sha256": {
        "title": "Corpus Fingerprint Sha256",
        "type": "string"
      },
      "estimated_prompt_tokens": {
        "anyOf": [
          {
            "type": "integer"
          },
          {
            "type": "null"
          }
        ],
        "title": "Estimated Prompt Tokens"
      },
      "index_id": {
        "title": "Index Id",
        "type": "string"
      },
      "k": {
        "title": "K",
        "type": "integer"
      },
      "mode": {
        "enum": [
          "bm25",
          "dense",
          "hybrid"
        ],
        "title": "Mode",
        "type": "string"
      },
      "model": {
        "anyOf": [
          {
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Model"
      },
      "provider": {
        "title": "Provider",
        "type": "string"
      },
      "provider_called": {
        "title": "Provider Called",
        "type": "boolean"
      },
      "provider_ms": {
        "anyOf": [
          {
            "minimum": 0.0,
            "type": "number"
          },
          {
            "type": "null"
          }
        ],
        "title": "Provider Ms"
      },
      "reason": {
        "$ref": "#/components/schemas/AbstentionReason"
      },
      "retrieved_count": {
        "minimum": 0.0,
        "title": "Retrieved Count",
        "type": "integer"
      },
      "selected_count": {
        "minimum": 0.0,
        "title": "Selected Count",
        "type": "integer"
      },
      "service_ms": {
        "minimum": 0.0,
        "title": "Service Ms",
        "type": "number"
      },
      "status": {
        "const": "abstain",
        "default": "abstain",
        "title": "Status",
        "type": "string"
      }
    },
    "required": [
      "index_id",
      "corpus_fingerprint_sha256",
      "mode",
      "k",
      "provider",
      "model",
      "provider_called",
      "retrieved_count",
      "selected_count",
      "estimated_prompt_tokens",
      "provider_ms",
      "service_ms",
      "reason"
    ],
    "title": "Abstained",
    "type": "object"
  },
  "AbstentionReason": {
    "description": "Stable reasons explaining why the RAG engine did not answer.",
    "enum": [
      "no_retrieved_evidence",
      "no_evidence_within_token_budget",
      "insufficient_evidence"
    ],
    "title": "AbstentionReason",
    "type": "string"
  },
  "AnswerCitation": {
    "additionalProperties": false,
    "properties": {
      "chunk_id": {
        "title": "Chunk Id",
        "type": "string"
      },
      "chunk_revision_sha256": {
        "title": "Chunk Revision Sha256",
        "type": "string"
      },
      "content_sha256": {
        "title": "Content Sha256",
        "type": "string"
      },
      "doc_id": {
        "title": "Doc Id",
        "type": "string"
      },
      "document_revision_sha256": {
        "anyOf": [
          {
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Document Revision Sha256"
      },
      "evidence_id": {
        "title": "Evidence Id",
        "type": "string"
      },
      "quote": {
        "anyOf": [
          {
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Quote"
      },
      "rank": {
        "minimum": 1.0,
        "title": "Rank",
        "type": "integer"
      },
      "source": {
        "anyOf": [
          {
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Source"
      },
      "text": {
        "title": "Text",
        "type": "string"
      },
      "title": {
        "anyOf": [
          {
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Title"
      }
    },
    "required": [
      "rank",
      "chunk_id",
      "doc_id",
      "title",
      "source",
      "text",
      "content_sha256",
      "chunk_revision_sha256",
      "document_revision_sha256",
      "evidence_id",
      "quote"
    ],
    "title": "AnswerCitation",
    "type": "object"
  },
  "AnswerRequest": {
    "additionalProperties": false,
    "description": "Reuse the existing validated query, mode and k contract.",
    "properties": {
      "k": {
        "default": 10,
        "maximum": 50.0,
        "minimum": 1.0,
        "title": "K",
        "type": "integer"
      },
      "mode": {
        "default": "hybrid",
        "enum": [
          "bm25",
          "dense",
          "hybrid"
        ],
        "title": "Mode",
        "type": "string"
      },
      "query": {
        "maxLength": 4096,
        "minLength": 1,
        "title": "Query",
        "type": "string"
      }
    },
    "required": [
      "query"
    ],
    "title": "AnswerRequest",
    "type": "object"
  },
  "Answered": {
    "additionalProperties": false,
    "properties": {
      "answer": {
        "minLength": 1,
        "title": "Answer",
        "type": "string"
      },
      "citations": {
        "items": {
          "$ref": "#/components/schemas/AnswerCitation"
        },
        "minItems": 1,
        "title": "Citations",
        "type": "array"
      },
      "corpus_fingerprint_sha256": {
        "title": "Corpus Fingerprint Sha256",
        "type": "string"
      },
      "estimated_prompt_tokens": {
        "anyOf": [
          {
            "type": "integer"
          },
          {
            "type": "null"
          }
        ],
        "title": "Estimated Prompt Tokens"
      },
      "index_id": {
        "title": "Index Id",
        "type": "string"
      },
      "k": {
        "title": "K",
        "type": "integer"
      },
      "mode": {
        "enum": [
          "bm25",
          "dense",
          "hybrid"
        ],
        "title": "Mode",
        "type": "string"
      },
      "model": {
        "anyOf": [
          {
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Model"
      },
      "provider": {
        "title": "Provider",
        "type": "string"
      },
      "provider_called": {
        "title": "Provider Called",
        "type": "boolean"
      },
      "provider_ms": {
        "anyOf": [
          {
            "minimum": 0.0,
            "type": "number"
          },
          {
            "type": "null"
          }
        ],
        "title": "Provider Ms"
      },
      "retrieved_count": {
        "minimum": 0.0,
        "title": "Retrieved Count",
        "type": "integer"
      },
      "selected_count": {
        "minimum": 0.0,
        "title": "Selected Count",
        "type": "integer"
      },
      "service_ms": {
        "minimum": 0.0,
        "title": "Service Ms",
        "type": "number"
      },
      "status": {
        "const": "answer",
        "default": "answer",
        "title": "Status",
        "type": "string"
      }
    },
    "required": [
      "index_id",
      "corpus_fingerprint_sha256",
      "mode",
      "k",
      "provider",
      "model",
      "provider_called",
      "retrieved_count",
      "selected_count",
      "estimated_prompt_tokens",
      "provider_ms",
      "service_ms",
      "answer",
      "citations"
    ],
    "title": "Answered",
    "type": "object"
  },
  "CompareRequest": {
    "additionalProperties": false,
    "properties": {
      "k": {
        "default": 10,
        "maximum": 50.0,
        "minimum": 1.0,
        "title": "K",
        "type": "integer"
      },
      "modes": {
        "items": {
          "enum": [
            "bm25",
            "dense",
            "hybrid"
          ],
          "type": "string"
        },
        "maxItems": 3,
        "minItems": 2,
        "title": "Modes",
        "type": "array"
      },
      "query": {
        "maxLength": 4096,
        "minLength": 1,
        "title": "Query",
        "type": "string"
      }
    },
    "required": [
      "query",
      "modes"
    ],
    "title": "CompareRequest",
    "type": "object"
  },
  "CompareResult": {
    "additionalProperties": false,
    "properties": {
      "results": {
        "items": {
          "$ref": "#/components/schemas/SearchResult"
        },
        "title": "Results",
        "type": "array"
      }
    },
    "required": [
      "results"
    ],
    "title": "CompareResult",
    "type": "object"
  },
  "ErrorResponse": {
    "additionalProperties": false,
    "properties": {
      "detail": {
        "title": "Detail",
        "type": "string"
      }
    },
    "required": [
      "detail"
    ],
    "title": "ErrorResponse",
    "type": "object"
  },
  "HTTPValidationError": {
    "properties": {
      "detail": {
        "items": {
          "$ref": "#/components/schemas/ValidationError"
        },
        "title": "Detail",
        "type": "array"
      }
    },
    "title": "HTTPValidationError",
    "type": "object"
  },
  "HealthResponse": {
    "additionalProperties": false,
    "properties": {
      "service": {
        "const": "enterprise-hybrid-search",
        "default": "enterprise-hybrid-search",
        "title": "Service",
        "type": "string"
      },
      "status": {
        "const": "ok",
        "default": "ok",
        "title": "Status",
        "type": "string"
      }
    },
    "title": "HealthResponse",
    "type": "object"
  },
  "ReadinessResponse": {
    "additionalProperties": false,
    "properties": {
      "ready": {
        "const": false,
        "default": false,
        "title": "Ready",
        "type": "boolean"
      },
      "reason": {
        "enum": [
          "lifespan_not_started",
          "backend_not_configured",
          "backend_initialization_failed"
        ],
        "title": "Reason",
        "type": "string"
      }
    },
    "required": [
      "reason"
    ],
    "title": "ReadinessResponse",
    "type": "object"
  },
  "RetrievalReady": {
    "additionalProperties": false,
    "properties": {
      "index_id": {
        "title": "Index Id",
        "type": "string"
      },
      "rag_ready": {
        "default": false,
        "title": "Rag Ready",
        "type": "boolean"
      },
      "ready": {
        "const": true,
        "default": true,
        "title": "Ready",
        "type": "boolean"
      },
      "scope": {
        "const": "retrieval",
        "default": "retrieval",
        "title": "Scope",
        "type": "string"
      }
    },
    "required": [
      "index_id"
    ],
    "title": "RetrievalReady",
    "type": "object"
  },
  "SearchHit": {
    "additionalProperties": false,
    "properties": {
      "chunk_id": {
        "title": "Chunk Id",
        "type": "string"
      },
      "chunk_revision_sha256": {
        "title": "Chunk Revision Sha256",
        "type": "string"
      },
      "content_sha256": {
        "title": "Content Sha256",
        "type": "string"
      },
      "doc_id": {
        "title": "Doc Id",
        "type": "string"
      },
      "document_revision_sha256": {
        "anyOf": [
          {
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Document Revision Sha256"
      },
      "rank": {
        "minimum": 1.0,
        "title": "Rank",
        "type": "integer"
      },
      "source": {
        "anyOf": [
          {
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Source"
      },
      "text": {
        "title": "Text",
        "type": "string"
      },
      "title": {
        "anyOf": [
          {
            "type": "string"
          },
          {
            "type": "null"
          }
        ],
        "title": "Title"
      }
    },
    "required": [
      "rank",
      "chunk_id",
      "doc_id",
      "title",
      "source",
      "text",
      "content_sha256",
      "chunk_revision_sha256",
      "document_revision_sha256"
    ],
    "title": "SearchHit",
    "type": "object"
  },
  "SearchRequest": {
    "additionalProperties": false,
    "properties": {
      "k": {
        "default": 10,
        "maximum": 50.0,
        "minimum": 1.0,
        "title": "K",
        "type": "integer"
      },
      "mode": {
        "default": "hybrid",
        "enum": [
          "bm25",
          "dense",
          "hybrid"
        ],
        "title": "Mode",
        "type": "string"
      },
      "query": {
        "maxLength": 4096,
        "minLength": 1,
        "title": "Query",
        "type": "string"
      }
    },
    "required": [
      "query"
    ],
    "title": "SearchRequest",
    "type": "object"
  },
  "SearchResult": {
    "additionalProperties": false,
    "properties": {
      "corpus_fingerprint_sha256": {
        "title": "Corpus Fingerprint Sha256",
        "type": "string"
      },
      "hits": {
        "items": {
          "$ref": "#/components/schemas/SearchHit"
        },
        "title": "Hits",
        "type": "array"
      },
      "index_id": {
        "title": "Index Id",
        "type": "string"
      },
      "k": {
        "title": "K",
        "type": "integer"
      },
      "mode": {
        "enum": [
          "bm25",
          "dense",
          "hybrid"
        ],
        "title": "Mode",
        "type": "string"
      },
      "rerank_ms": {
        "minimum": 0.0,
        "title": "Rerank Ms",
        "type": "number"
      },
      "retrieval_ms": {
        "minimum": 0.0,
        "title": "Retrieval Ms",
        "type": "number"
      },
      "service_ms": {
        "minimum": 0.0,
        "title": "Service Ms",
        "type": "number"
      }
    },
    "required": [
      "mode",
      "index_id",
      "corpus_fingerprint_sha256",
      "k",
      "hits",
      "retrieval_ms",
      "rerank_ms",
      "service_ms"
    ],
    "title": "SearchResult",
    "type": "object"
  },
  "ValidationError": {
    "properties": {
      "ctx": {
        "title": "Context",
        "type": "object"
      },
      "input": {
        "title": "Input"
      },
      "loc": {
        "items": {
          "anyOf": [
            {
              "type": "string"
            },
            {
              "type": "integer"
            }
          ]
        },
        "title": "Location",
        "type": "array"
      },
      "msg": {
        "title": "Message",
        "type": "string"
      },
      "type": {
        "title": "Error Type",
        "type": "string"
      }
    },
    "required": [
      "loc",
      "msg",
      "type"
    ],
    "title": "ValidationError",
    "type": "object"
  }
} as const;
export const operations = {
  "/health": {
    "method": "GET",
    "authenticated": false,
    "request": null,
    "responses": {
      "200": {
        "$ref": "#/components/schemas/HealthResponse"
      },
      "400": {
        "properties": {
          "detail": {
            "type": "string"
          }
        },
        "required": [
          "detail"
        ],
        "type": "object"
      },
      "408": {
        "properties": {
          "detail": {
            "type": "string"
          }
        },
        "required": [
          "detail"
        ],
        "type": "object"
      },
      "413": {
        "properties": {
          "detail": {
            "type": "string"
          }
        },
        "required": [
          "detail"
        ],
        "type": "object"
      },
      "415": {
        "properties": {
          "detail": {
            "type": "string"
          }
        },
        "required": [
          "detail"
        ],
        "type": "object"
      }
    }
  },
  "/ready": {
    "method": "GET",
    "authenticated": true,
    "request": null,
    "responses": {
      "200": {
        "$ref": "#/components/schemas/RetrievalReady"
      },
      "400": {
        "properties": {
          "detail": {
            "type": "string"
          }
        },
        "required": [
          "detail"
        ],
        "type": "object"
      },
      "401": {
        "properties": {
          "detail": {
            "type": "string"
          }
        },
        "required": [
          "detail"
        ],
        "type": "object"
      },
      "408": {
        "properties": {
          "detail": {
            "type": "string"
          }
        },
        "required": [
          "detail"
        ],
        "type": "object"
      },
      "413": {
        "properties": {
          "detail": {
            "type": "string"
          }
        },
        "required": [
          "detail"
        ],
        "type": "object"
      },
      "415": {
        "properties": {
          "detail": {
            "type": "string"
          }
        },
        "required": [
          "detail"
        ],
        "type": "object"
      },
      "503": {
        "$ref": "#/components/schemas/ReadinessResponse"
      }
    }
  },
  "/v1/answer": {
    "method": "POST",
    "authenticated": true,
    "request": {
      "$ref": "#/components/schemas/AnswerRequest"
    },
    "responses": {
      "200": {
        "discriminator": {
          "mapping": {
            "abstain": "#/components/schemas/Abstained",
            "answer": "#/components/schemas/Answered"
          },
          "propertyName": "status"
        },
        "oneOf": [
          {
            "$ref": "#/components/schemas/Answered"
          },
          {
            "$ref": "#/components/schemas/Abstained"
          }
        ],
        "title": "Response Answer V1 Answer Post"
      },
      "400": {
        "properties": {
          "detail": {
            "type": "string"
          }
        },
        "required": [
          "detail"
        ],
        "type": "object"
      },
      "401": {
        "properties": {
          "detail": {
            "type": "string"
          }
        },
        "required": [
          "detail"
        ],
        "type": "object"
      },
      "408": {
        "properties": {
          "detail": {
            "type": "string"
          }
        },
        "required": [
          "detail"
        ],
        "type": "object"
      },
      "413": {
        "$ref": "#/components/schemas/ErrorResponse"
      },
      "415": {
        "properties": {
          "detail": {
            "type": "string"
          }
        },
        "required": [
          "detail"
        ],
        "type": "object"
      },
      "422": {
        "$ref": "#/components/schemas/HTTPValidationError"
      },
      "500": {
        "$ref": "#/components/schemas/ErrorResponse"
      },
      "502": {
        "$ref": "#/components/schemas/ErrorResponse"
      },
      "503": {
        "$ref": "#/components/schemas/ErrorResponse"
      },
      "504": {
        "$ref": "#/components/schemas/ErrorResponse"
      }
    }
  },
  "/v1/compare": {
    "method": "POST",
    "authenticated": true,
    "request": {
      "$ref": "#/components/schemas/CompareRequest"
    },
    "responses": {
      "200": {
        "$ref": "#/components/schemas/CompareResult"
      },
      "400": {
        "properties": {
          "detail": {
            "type": "string"
          }
        },
        "required": [
          "detail"
        ],
        "type": "object"
      },
      "401": {
        "properties": {
          "detail": {
            "type": "string"
          }
        },
        "required": [
          "detail"
        ],
        "type": "object"
      },
      "408": {
        "properties": {
          "detail": {
            "type": "string"
          }
        },
        "required": [
          "detail"
        ],
        "type": "object"
      },
      "413": {
        "properties": {
          "detail": {
            "type": "string"
          }
        },
        "required": [
          "detail"
        ],
        "type": "object"
      },
      "415": {
        "properties": {
          "detail": {
            "type": "string"
          }
        },
        "required": [
          "detail"
        ],
        "type": "object"
      },
      "422": {
        "$ref": "#/components/schemas/HTTPValidationError"
      },
      "500": {
        "$ref": "#/components/schemas/ErrorResponse"
      },
      "503": {
        "$ref": "#/components/schemas/ErrorResponse"
      },
      "504": {
        "$ref": "#/components/schemas/ErrorResponse"
      }
    }
  },
  "/v1/search": {
    "method": "POST",
    "authenticated": true,
    "request": {
      "$ref": "#/components/schemas/SearchRequest"
    },
    "responses": {
      "200": {
        "$ref": "#/components/schemas/SearchResult"
      },
      "400": {
        "properties": {
          "detail": {
            "type": "string"
          }
        },
        "required": [
          "detail"
        ],
        "type": "object"
      },
      "401": {
        "properties": {
          "detail": {
            "type": "string"
          }
        },
        "required": [
          "detail"
        ],
        "type": "object"
      },
      "408": {
        "properties": {
          "detail": {
            "type": "string"
          }
        },
        "required": [
          "detail"
        ],
        "type": "object"
      },
      "413": {
        "properties": {
          "detail": {
            "type": "string"
          }
        },
        "required": [
          "detail"
        ],
        "type": "object"
      },
      "415": {
        "properties": {
          "detail": {
            "type": "string"
          }
        },
        "required": [
          "detail"
        ],
        "type": "object"
      },
      "422": {
        "$ref": "#/components/schemas/HTTPValidationError"
      },
      "500": {
        "$ref": "#/components/schemas/ErrorResponse"
      },
      "503": {
        "$ref": "#/components/schemas/ErrorResponse"
      },
      "504": {
        "$ref": "#/components/schemas/ErrorResponse"
      }
    }
  }
} as const;
