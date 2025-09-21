import axios from 'axios';
import { config } from './config.js';

const client = axios.create({
  baseURL: config.API_BASE_URL,
  timeout: config.REQUEST_TIMEOUT,
  headers: {
    'Content-Type': 'application/json',
  },
});

export async function classifyPaper({ title, abstract, includeMethodology, topK }) {
  try {
    const response = await client.post('/classify', {
      title,
      abstract,
      options: {
        include_methodology: includeMethodology,
        top_k_subfields: topK,
      },
    });
    return response.data;
  } catch (error) {
    if (error.response && error.response.data?.detail) {
      throw new Error(error.response.data.detail);
    }
    throw new Error('Unable to classify paper. Please try again.');
  }
}
