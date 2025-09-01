// src/services/api.ts

export interface PlateRecognitionResponse {
  success: boolean;
  plate_number: string;
  timestamp: string;
  confidence?: number;
  processing_time?: number;
  error?: string;
}

export interface PlateHistoryItem {
  id: number;
  number: string;
  timestamp: string;
  image_path?: string;
  confidence?: number;
}

export interface StatsResponse {
  total_records: number;
  today_records: number;
  most_recent: {
    plate: string | null;
    timestamp: string | null;
  };
}

const API_BASE_URL = 'http://localhost:8000/api';

export const recognizePlate = async (imageFile: File): Promise<PlateRecognitionResponse> => {
  const formData = new FormData();
  formData.append('file', imageFile);
  
  const response = await fetch(`${API_BASE_URL}/recognize/image`, {
    method: 'POST',
    body: formData,
  });
  
  if (!response.ok) {
    throw new Error(`API error: ${response.status}`);
  }
  
  return response.json();
};

export const getHistory = async (limit: number = 100): Promise<PlateHistoryItem[]> => {
  try {
    const response = await fetch(`${API_BASE_URL}/history?limit=${limit}`);
    
    if (!response.ok) {
      throw new Error(`API error: ${response.status}`);
    }
    
    const data = await response.json();
    return Array.isArray(data) ? data : [];
  } catch (error) {
    console.error('Failed to fetch history:', error);
    throw error;
  }
};

export const getStats = async (): Promise<StatsResponse> => {
  const response = await fetch(`${API_BASE_URL}/stats`);
  
  if (!response.ok) {
    throw new Error(`API error: ${response.status}`);
  }
  
  return response.json();
};

export const healthCheck = async (): Promise<{ status: string; message: string }> => {
  const response = await fetch(`${API_BASE_URL}/health`);
  
  if (!response.ok) {
    throw new Error(`API error: ${response.status}`);
  }
  
  return response.json();
};