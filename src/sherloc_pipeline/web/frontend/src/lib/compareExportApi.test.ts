import { afterEach, expect, it, vi } from 'vitest';
import { downloadComparison, proofComparison } from './api';
import type { ExportRequest } from './compareTypes';
import { clearSessionState, sessionRequests } from './stores';

vi.mock('./auth', () => ({
  bootstrapAuthReady: Promise.resolve(null),
  getSession: () => ({ mode: 'dev' }),
}));

const body={revision:3,rows:[],outputs:[{format:'pdf'}],display:{}} as unknown as ExportRequest;

afterEach(() => {
  clearSessionState();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

it('posts the requested vector output and proof digest and refuses a non-archive response',async () => {
  const transport=vi.fn().mockResolvedValue(new Response('No archive',{status:200}));
  vi.stubGlobal('fetch',transport);
  await expect(downloadComparison(body,'proof',new AbortController().signal)).rejects.toMatchObject({status:502});
  expect(JSON.parse(transport.mock.calls[0][1].body)).toEqual({...body,mode:'download',expected_proof_digest:'proof'});
});

it('cancels a comparison in its retry interval without waiting or starting another computation',async () => {
  vi.useFakeTimers();
  const transport=vi.fn().mockResolvedValue(new Response('{}',{status:429,headers:{'Retry-After':'60'}}));
  vi.stubGlobal('fetch',transport);
  const controller=new AbortController();
  const reply=expect(proofComparison(body,controller.signal)).rejects.toMatchObject({name:'AbortError'});
  await vi.advanceTimersByTimeAsync(10);
  controller.abort();
  await reply;
  expect(transport).toHaveBeenCalledOnce();
  expect(sessionRequests.size).toBe(0);
});
