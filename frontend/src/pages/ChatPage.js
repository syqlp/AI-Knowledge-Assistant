// frontend/src/pages/ChatPage.js
import React, { useState, useEffect, useRef } from 'react';
import {
  Box,
  Grid,
  Paper,
  TextField,
  Button,
  Typography,
  AppBar,
  Toolbar,
  IconButton,
  Drawer,
  List,
  ListItem,
  ListItemIcon,
  ListItemText,
  Divider,
  Select,
  MenuItem,
  FormControl,
  InputLabel,
  Slider,
  Chip,
  CircularProgress,
  Alert,
  Snackbar,
  useTheme
} from '@mui/material';
import {
  Menu as MenuIcon,
  Send as SendIcon,
  Settings as SettingsIcon,
  Book as BookIcon,
  Psychology as PsychologyIcon,
  DarkMode as DarkModeIcon,
  LightMode as LightModeIcon,
  Refresh as RefreshIcon
} from '@mui/icons-material';
import ReactMarkdown from 'react-markdown';
import { Prism as SyntaxHighlighter } from 'react-syntax-highlighter';
import { vscDarkPlus } from 'react-syntax-highlighter/dist/esm/styles/prism';
import api from '../services/api';

const drawerWidth = 300;

const ChatPage = () => {
  const theme = useTheme();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [messages, setMessages] = useState([]);
  const [inputMessage, setInputMessage] = useState('');
  const [loading, setLoading] = useState(false);
  const [apiStatus, setApiStatus] = useState('checking');
  const [stats, setStats] = useState({ documents_count: 0 });
  const [snackbar, setSnackbar] = useState({ open: false, message: '', severity: 'info' });
  
  // 模型配置
  const [modelConfig, setModelConfig] = useState({
    model: 'deepseek-chat',  // 默认用 deepseek
    temperature: 0.7,
    topK: 3
  });

  // 可用模型列表
  const [availableModels, setAvailableModels] = useState([
    { id: 'mock', name: '🛠️ 模拟模式' },
    { id: 'deepseek', name: '🤖 DeepSeek Chat' }
  ]);

  const messagesEndRef = useRef(null);

  // 检查API状态
  useEffect(() => {
    checkApiStatus();
    loadModels();
  }, []);

  // 滚动到底部
  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  const checkApiStatus = async () => {
    try {
      const data = await api.healthCheck();
      setApiStatus('online');
      setStats(data);
      showSnackbar('API连接成功', 'success');
    } catch (error) {
      setApiStatus('offline');
      showSnackbar('无法连接到API服务，请确保后端已启动', 'error');
    }
  };

  const loadModels = async () => {
    try {
      const data = await api.getModels();
      if (data && data.models) {
        setAvailableModels(data.models);
      }
    } catch (error) {
      console.error('加载模型列表失败:', error);
    }
  };

  const showSnackbar = (message, severity = 'info') => {
    setSnackbar({ open: true, message, severity });
  };

  const handleDrawerToggle = () => {
    setMobileOpen(!mobileOpen);
  };

  const handleSendMessage = async () => {
    if (!inputMessage.trim() || loading) return;
  
    const userMessage = {
      role: 'user',
      content: inputMessage,
      timestamp: new Date().toISOString()
    };
    setMessages(prev => [...prev, userMessage]);
    setInputMessage('');
    setLoading(true);
  
    try {
      console.log('🔍 发送请求:', {
        url: 'http://localhost:8000/rag/query',
        data: {
          query: inputMessage,
          model_type: modelConfig.model,
          top_k: modelConfig.topK,
          temperature: modelConfig.temperature
        }
      });
  
      const response = await fetch('http://localhost:8000/rag/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query: inputMessage,
          model_type: modelConfig.model,
          top_k: modelConfig.topK,
          temperature: modelConfig.temperature
        })
      });
  
      console.log('📡 响应状态:', response.status);
      
      const responseText = await response.text();
      console.log('📦 原始响应:', responseText);
  
      let data;
      try {
        data = JSON.parse(responseText);
        console.log('✅ 解析后的数据:', data);
      } catch (e) {
        console.error('❌ JSON解析失败:', e);
        showSnackbar('服务器返回了无效的数据格式', 'error');
        setLoading(false);
        return;
      }
  
      if (data && data.success === true) {
        console.log('✅ 成功获取回答');
        const assistantMessage = {
          role: 'assistant',
          content: data.answer || '无回答内容',
          sources: Array.isArray(data.docs) ? data.docs : [],
          timestamp: new Date().toISOString()
        };
        setMessages(prev => [...prev, assistantMessage]);
      } else {
        // 后端有时会在 success=False 时给出可读的 answer，例如“没有找到相关文档”
        if (data && data.answer) {
          const assistantMessage = {
            role: 'assistant',
            content: data.answer,
            sources: Array.isArray(data.docs) ? data.docs : [],
            timestamp: new Date().toISOString()
          };
          setMessages(prev => [...prev, assistantMessage]);
        }
        console.error('❌ API返回错误:', data?.error || data?.answer || '未知错误');
        showSnackbar(data?.error || '生成回答失败', 'error');
      }
    } catch (error) {
      console.error('❌ 网络请求异常:', error);
      showSnackbar('请求失败: ' + error.message, 'error');
    } finally {
      setLoading(false);
    }
  };

  const handleKeyPress = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSendMessage();
    }
  };

  const clearHistory = () => {
    setMessages([]);
    showSnackbar('对话历史已清空', 'info');
  };

  // 侧边栏内容
  const drawer = (
    <Box sx={{ overflow: 'auto' }}>
      <Toolbar>
        <Typography variant="h6" noWrap component="div">
          ⚙️ 配置面板
        </Typography>
      </Toolbar>
      <Divider />
      
      <List>
        <ListItem>
          <ListItemIcon>
            <PsychologyIcon />
          </ListItemIcon>
          <ListItemText 
            primary="API状态" 
            secondary={
              <Chip 
                label={apiStatus === 'online' ? '在线' : '离线'}
                color={apiStatus === 'online' ? 'success' : 'error'}
                size="small"
              />
            }
          />
        </ListItem>

        <ListItem>
          <ListItemIcon>
            <BookIcon />
          </ListItemIcon>
          <ListItemText 
            primary="文档数量" 
            secondary={stats.documents_count || 0}
          />
        </ListItem>
      </List>

      <Divider />
      
      <Box sx={{ p: 2 }}>
        <Typography variant="subtitle2" gutterBottom>
          模型选择
        </Typography>
        <FormControl fullWidth size="small" sx={{ mb: 2 }}>
          <Select
            value={modelConfig.model}
            onChange={(e) => setModelConfig({...modelConfig, model: e.target.value})}
          >
            {availableModels.map(model => (
              <MenuItem key={model.id} value={model.id}>
                {model.name}
              </MenuItem>
            ))}
          </Select>
        </FormControl>

        {/* 完全移除 API Key 输入框 */}

        <Typography variant="subtitle2" gutterBottom>
          Temperature: {modelConfig.temperature}
        </Typography>
        <Slider
          size="small"
          value={modelConfig.temperature}
          onChange={(e, val) => setModelConfig({...modelConfig, temperature: val})}
          min={0}
          max={2}
          step={0.1}
          sx={{ mb: 2 }}
        />

        <Typography variant="subtitle2" gutterBottom>
          检索文档数: {modelConfig.topK}
        </Typography>
        <Slider
          size="small"
          value={modelConfig.topK}
          onChange={(e, val) => setModelConfig({...modelConfig, topK: val})}
          min={1}
          max={10}
          step={1}
          marks
          sx={{ mb: 2 }}
        />

        <Button
          fullWidth
          variant="outlined"
          startIcon={<RefreshIcon />}
          onClick={clearHistory}
          sx={{ mt: 2 }}
        >
          清空对话
        </Button>
      </Box>
    </Box>
  );

  return (
    <Box sx={{ display: 'flex' }}>
      <AppBar position="fixed" sx={{ zIndex: theme.zIndex.drawer + 1 }}>
        <Toolbar>
          <IconButton
            color="inherit"
            aria-label="open drawer"
            edge="start"
            onClick={handleDrawerToggle}
            sx={{ mr: 2, display: { sm: 'none' } }}
          >
            <MenuIcon />
          </IconButton>
          <Typography variant="h6" noWrap component="div" sx={{ flexGrow: 1 }}>
            🤖 AI企业知识库问答系统
          </Typography>
          <Chip 
            label={`文档数: ${stats.documents_count || 0}`}
            color="primary"
            variant="outlined"
            sx={{ mr: 2 }}
          />
          <IconButton color="inherit">
            {theme.palette.mode === 'dark' ? <LightModeIcon /> : <DarkModeIcon />}
          </IconButton>
        </Toolbar>
      </AppBar>

      <Box
        component="nav"
        sx={{ width: { sm: drawerWidth }, flexShrink: { sm: 0 } }}
      >
        <Drawer
          variant="temporary"
          open={mobileOpen}
          onClose={handleDrawerToggle}
          ModalProps={{ keepMounted: true }}
          sx={{
            display: { xs: 'block', sm: 'none' },
            '& .MuiDrawer-paper': { width: drawerWidth }
          }}
        >
          {drawer}
        </Drawer>
        <Drawer
          variant="permanent"
          sx={{
            display: { xs: 'none', sm: 'block' },
            '& .MuiDrawer-paper': { width: drawerWidth }
          }}
          open
        >
          {drawer}
        </Drawer>
      </Box>

      <Box
        component="main"
        sx={{
          flexGrow: 1,
          p: 3,
          width: { sm: `calc(100% - ${drawerWidth}px)` },
          height: '100vh',
          display: 'flex',
          flexDirection: 'column'
        }}
      >
        <Toolbar />

        {/* 聊天消息区域 */}
        <Box sx={{ flexGrow: 1, overflow: 'auto', mb: 2 }}>
          {messages.length === 0 ? (
            <Box sx={{ 
              height: '100%', 
              display: 'flex', 
              alignItems: 'center', 
              justifyContent: 'center',
              flexDirection: 'column',
              color: 'text.secondary'
            }}>
              <PsychologyIcon sx={{ fontSize: 60, mb: 2, opacity: 0.5 }} />
              <Typography variant="h6">开始你的第一个问题</Typography>
              <Typography variant="body2">
                例如："考勤制度有哪些规定？" 或 "Python怎么学习？"
              </Typography>
            </Box>
          ) : (
            messages.map((msg, index) => (
              <Box
                key={index}
                sx={{
                  display: 'flex',
                  justifyContent: msg.role === 'user' ? 'flex-end' : 'flex-start',
                  mb: 2
                }}
              >
                <Paper
                  elevation={1}
                  sx={{
                    p: 2,
                    maxWidth: '70%',
                    bgcolor: msg.role === 'user' ? 'primary.light' : 'background.paper',
                    color: msg.role === 'user' ? 'white' : 'text.primary'
                  }}
                >
                  {msg.role === 'user' ? (
                    <Typography>{msg.content}</Typography>
                  ) : (
                    <>
                      <ReactMarkdown
                        components={{
                          code({node, inline, className, children, ...props}) {
                            const match = /language-(\w+)/.exec(className || '');
                            return !inline && match ? (
                              <SyntaxHighlighter
                                style={vscDarkPlus}
                                language={match[1]}
                                PreTag="div"
                                {...props}
                              >
                                {String(children).replace(/\n$/, '')}
                              </SyntaxHighlighter>
                            ) : (
                              <code className={className} {...props}>
                                {children}
                              </code>
                            );
                          }
                        }}
                      >
                        {msg.content}
                      </ReactMarkdown>
                      
                      {msg.sources && msg.sources.length > 0 && (
                        <Box sx={{ mt: 2, pt: 2, borderTop: '1px solid #eee' }}>
                          <Typography variant="caption" color="text.secondary">
                            来源文档:
                          </Typography>
                          {msg.sources.map((source, i) => (
                            <Chip
                              key={i}
                              size="small"
                              label={`${source.name} (${(source.score*100).toFixed(1)}%)`}
                              sx={{ mr: 1, mt: 1 }}
                            />
                          ))}
                        </Box>
                      )}
                    </>
                  )}
                  <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mt: 1 }}>
                    {new Date(msg.timestamp).toLocaleTimeString()}
                  </Typography>
                </Paper>
              </Box>
            ))
          )}
          {loading && (
            <Box sx={{ display: 'flex', justifyContent: 'flex-start', mb: 2 }}>
              <Paper elevation={1} sx={{ p: 2, bgcolor: 'background.paper' }}>
                <CircularProgress size={20} sx={{ mr: 1 }} />
                <Typography component="span" variant="body2">AI正在思考...</Typography>
              </Paper>
            </Box>
          )}
          <div ref={messagesEndRef} />
        </Box>

        {/* 输入区域 */}
        <Paper elevation={3} sx={{ p: 2 }}>
          <Grid container spacing={2}>
            <Grid item xs>
              <TextField
                fullWidth
                multiline
                maxRows={4}
                placeholder="输入你的问题..."
                value={inputMessage}
                onChange={(e) => setInputMessage(e.target.value)}
                onKeyPress={handleKeyPress}
                disabled={loading || apiStatus === 'offline'}
              />
            </Grid>
            <Grid item>
              <Button
                variant="contained"
                endIcon={<SendIcon />}
                onClick={handleSendMessage}
                disabled={!inputMessage.trim() || loading || apiStatus === 'offline'}
                sx={{ height: '100%' }}
              >
                发送
              </Button>
            </Grid>
          </Grid>
        </Paper>
      </Box>

      <Snackbar
        open={snackbar.open}
        autoHideDuration={6000}
        onClose={() => setSnackbar({...snackbar, open: false})}
      >
        <Alert severity={snackbar.severity} sx={{ width: '100%' }}>
          {snackbar.message}
        </Alert>
      </Snackbar>
    </Box>
  );
};

export default ChatPage;