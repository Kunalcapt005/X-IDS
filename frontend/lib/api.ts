const BASE=process.env.NEXT_PUBLIC_API_BASE_URL??"http://localhost:8000";
async function req<T>(path:string,init?:RequestInit):Promise<T>{const r=await fetch(`${BASE}${path}`,{...init,cache:"no-store",headers:{"Content-Type":"application/json",...(init?.headers??{})}});if(!r.ok){let msg=`API request failed (${r.status})`;try{msg=(await r.json()).detail??msg}catch{}throw new Error(msg)}return r.json() as Promise<T>}
export const getHealth=()=>req<import("../types/api").Health>("/health");
export const getModels=()=>req<{default_model:string|null;models:import("../types/api").ModelInfo[]}>("/models");
export const createSession=(body:{model_file:string;dataset_source:string;replay_rate:number;max_flows:number})=>req<import("../types/api").SessionCreated>("/sessions",{method:"POST",body:JSON.stringify(body)});
export const getSession=(id:number)=>req<import("../types/api").SessionSummary>(`/sessions/${id}`);
export const getAlerts=(id:number)=>req<{session_id:number;total:number;alerts:import("../types/api").Alert[]}>(`/sessions/${id}/alerts?limit=100&offset=0`);
export const getSessionOverview=(id:number)=>req<import("../types/api").SessionOverview>(`/sessions/${id}/overview`);

export async function uploadDataset(file:File):Promise<{dataset_source:string;filename:string}>{
  const form=new FormData();
  form.append("file",file);
  const response=await fetch(`${BASE}/datasets/upload`,{method:"POST",body:form,cache:"no-store"});
  if(!response.ok){let message=`Dataset upload failed (${response.status})`;try{message=(await response.json()).detail??message}catch{}throw new Error(message)}
  return response.json() as Promise<{dataset_source:string;filename:string}>;
}
