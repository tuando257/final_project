export const config = {
  API_BASE_URL: import.meta.env.VITE_API_URL || 'http://localhost:8000/api',
  REQUEST_TIMEOUT: 30000,
  MIN_ABSTRACT_LENGTH: 50,
  MAX_ABSTRACT_LENGTH: 5000,
};
