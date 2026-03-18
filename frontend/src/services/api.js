// frontend/src/services/api.js
import axios from 'axios';

const API_BASE_URL = 'http://localhost:8000';

class ApiService {
  constructor() {
    this.client = axios.create({
      baseURL: API_BASE_URL,
      timeout: 30000,
      headers: {
        'Content-Type': 'application/json',
      },
    });
  }

  // 健康检查
  async healthCheck() {
    try {
      const response = await this.client.get('/health');
      return response.data;
    } catch (error) {
      console.error('Health check failed:', error);
      throw error;
    }
  }

  // 知识库查询（仅检索）
  async searchKnowledgeBase(query, topK = 3) {
    try {
      const response = await this.client.post('/chat/knowledge_base_chat', {
        query,
        top_k: topK
      });
      return response.data;
    } catch (error) {
      console.error('Search failed:', error);
      throw error;
    }
  }

  // DeepSeek 问答
  async chatWithDeepSeek(query, model, apiKey, topK = 3, temperature = 0.7) {
    try {
      const response = await this.client.post('/deepseek/chat', {
        query,
        model,
        api_key: apiKey,
        top_k: topK,
        temperature
      });
      return response.data;
    } catch (error) {
      console.error('DeepSeek chat failed:', error);
      throw error;
    }
  }

  // 获取可用模型列表
  async getModels() {
    try {
      const response = await this.client.get('/deepseek/models');
      return response.data;
    } catch (error) {
      console.error('Get models failed:', error);
      throw error;
    }
  }

  // 获取文档列表
  async getDocuments(skip = 0, limit = 10) {
    try {
      const response = await this.client.get(`/documents?skip=${skip}&limit=${limit}`);
      return response.data;
    } catch (error) {
      console.error('Get documents failed:', error);
      throw error;
    }
  }
}

export default new ApiService();