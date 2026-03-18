// frontend/src/pages/TestPage.js
import React, { useState } from 'react';
import { Button, TextField, Paper, Typography, Box } from '@mui/material';

const TestPage = () => {
  const [query, setQuery] = useState('');
  const [response, setResponse] = useState('');
  const [loading, setLoading] = useState(false);

  const testApi = async () => {
    setLoading(true);
    try {
      const res = await fetch('http://localhost:8000/rag/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query: query || '你好',
          model_type: 'mock',
          top_k: 3
        })
      });
      
      const text = await res.text();
      setResponse(`状态码: ${res.status}\n\n原始响应:\n${text}`);
    } catch (error) {
      setResponse(`错误: ${error.message}`);
    }
    setLoading(false);
  };

  return (
    <Box sx={{ p: 3 }}>
      <Typography variant="h4" gutterBottom>API 测试页面</Typography>
      <Paper sx={{ p: 2, mb: 2 }}>
        <TextField
          fullWidth
          label="测试查询"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          sx={{ mb: 2 }}
        />
        <Button 
          variant="contained" 
          onClick={testApi}
          disabled={loading}
        >
          {loading ? '测试中...' : '测试 API'}
        </Button>
      </Paper>
      <Paper sx={{ p: 2 }}>
        <Typography variant="h6" gutterBottom>响应结果:</Typography>
        <pre style={{ whiteSpace: 'pre-wrap', wordBreak: 'break-word' }}>
          {response || '暂无数据'}
        </pre>
      </Paper>
    </Box>
  );
};

export default TestPage;