import axios from 'axios';

export class ApiClientError extends Error {
  constructor({ code = 'REQUEST_FAILED', message = 'API request failed', status = null, details = null, timestamp = null }) {
    super(message);
    this.name = 'ApiClientError';
    this.code = code;
    this.status = status;
    this.details = details;
    this.timestamp = timestamp;
  }
}

export function cleanQueryParams(params = {}) {
  const cleaned = {};
  Object.entries(params).forEach(([key, value]) => {
    if (value !== undefined && value !== null && value !== '') {
      cleaned[key] = value;
    }
  });
  return cleaned;
}

export function normalizeAxiosError(error) {
  if (error instanceof ApiClientError) {
    return error;
  }
  if (axios.isCancel?.(error) || error?.code === 'ERR_CANCELED') {
    return new ApiClientError({
      code: 'REQUEST_CANCELED',
      message: 'Request superseded by newer update.',
      status: null,
    });
  }

  const response = error?.response;
  if (response) {
    const body = response.data;
    if (body && typeof body === 'object' && body.success === false && body.error) {
      return new ApiClientError({
        code: body.error.code || `HTTP_${response.status}`,
        message: body.error.message || `Server returned HTTP ${response.status}`,
        status: response.status,
        details: body.error.details ?? null,
        timestamp: body.error.timestamp ?? null,
      });
    }
    return new ApiClientError({
      code: `HTTP_${response.status}`,
      message:
        (typeof body?.detail === 'string' ? body.detail : null) ||
        response.statusText ||
        `Server returned HTTP ${response.status}`,
      status: response.status,
      details: body ?? null,
    });
  }

  return new ApiClientError({
    code: 'NETWORK_ERROR',
    message: error?.message || 'Unable to reach FastAPI backend service.',
    status: null,
  });
}

export function createApiHttpClient(baseURL) {
  const client = axios.create({
    baseURL: String(baseURL || 'http://127.0.0.1:8000').replace(/\/+$/, ''),
    timeout: 10000,
    headers: {
      Accept: 'application/json',
    },
  });

  client.interceptors.response.use(
    (response) => response,
    (error) => Promise.reject(normalizeAxiosError(error))
  );

  return client;
}

export function unwrapApiEnvelope(axiosResponse) {
  const payload = axiosResponse?.data;
  if (payload && typeof payload === 'object' && 'success' in payload) {
    if (payload.success === false) {
      throw new ApiClientError({
        code: payload.error?.code || 'API_ERROR',
        message: payload.error?.message || 'API returned unsuccessful payload.',
        status: axiosResponse.status ?? null,
        details: payload.error?.details ?? null,
        timestamp: payload.error?.timestamp ?? null,
      });
    }
    return {
      data: payload.data,
      serverTimestamp: payload.timestamp ?? null,
    };
  }
  return {
    data: payload,
    serverTimestamp: null,
  };
}
