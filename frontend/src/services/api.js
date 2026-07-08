import axios from 'axios'

const API_BASE_URL = '/api'

const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 60000,
  headers: {
    'Content-Type': 'application/json',
  },
})

// 聊天相关 API
export const chatAPI = {
  sendMessage: async (sessionId, message, filterJournals = false) => {
    const response = await api.post('/chat', {
      session_id: sessionId,
      message,
      filter_journals: filterJournals,
    })
    return response.data
  },

  getHistory: async (sessionId) => {
    const response = await api.get(`/chat/history/${sessionId}`)
    return response.data
  },

  clearHistory: async (sessionId) => {
    const response = await api.delete(`/chat/history/${sessionId}`)
    return response.data
  },
}

// 论文总结 API
export const summaryAPI = {
  summarizePapers: async (papers, userQuery) => {
    const response = await api.post('/summarize/papers', {
      papers,
      user_query: userQuery,
    })
    return response.data
  },

  summarizeByQuery: async (query, maxPapers = 10) => {
    const response = await api.post('/summarize/query', {
      query,
      max_papers: maxPapers,
    })
    return response.data
  },
}

// 文件夹管理 API
export const folderAPI = {
  getAllFolders: async () => {
    const response = await api.get('/folders')
    return response.data
  },

  createFolder: async (name) => {
    const response = await api.post('/folders', { name })
    return response.data
  },

  updateFolder: async (folderId, name) => {
    const response = await api.put(`/folders/${folderId}`, { name })
    return response.data
  },

  deleteFolder: async (folderId) => {
    const response = await api.delete(`/folders/${folderId}`)
    return response.data
  },

  getFolderSessions: async (folderId) => {
    const response = await api.get(`/folders/${folderId}/sessions`)
    return response.data
  },

  exportFolder: async (folderId) => {
    const response = await api.post(`/folders/${folderId}/export`)
    return response.data
  },

  getSessionFolder: async (sessionId) => {
    const response = await api.get(`/sessions/${sessionId}/folder`)
    return response.data
  },

  assignSessionToFolder: async (sessionId, folderId) => {
    const response = await api.post(`/sessions/${sessionId}/folder/${folderId}`)
    return response.data
  },
}

// RAG API
export const ragAPI = {
  askQuestion: async (question) => {
    const response = await api.post('/rag/qa', { question })
    return response.data
  },

  addDocument: async (formData) => {
    const response = await api.post('/rag/add', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
    })
    return response.data
  },

  listDocuments: async () => {
    const response = await api.get('/rag/documents')
    return response.data
  },

  deleteDocument: async (docId) => {
    const response = await api.delete(`/rag/documents/${docId}`)
    return response.data
  },
}

// 健康检查
export const healthAPI = {
  checkStatus: async () => {
    const response = await api.get('/')
    return response.data
  },
}

export default api