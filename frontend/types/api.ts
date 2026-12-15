export interface Health{status:string;service:string;model_artifacts_available:boolean;model_count:number;default_model:string|null;database_available:boolean}
export interface ModelInfo{model_file:string;name:string;algorithm:string;strategy:string;feature_count:number|null;evaluation_metrics?:{validation?:{macro_f1?:number;[key:string]:unknown};test?:{macro_f1?:number;[key:string]:unknown}}}
export interface Alert{id:number;flow_id:number;predicted_label:string;confidence:number;severity:string;created_at:string}
export interface SessionCreated{id:number;status:string;replay_rate:number;max_flows:number|null;started_at:string;completed_at:string|null;model_file:string|null}
export interface SessionSummary extends SessionCreated{flow_count:number;alert_count:number}
export interface SessionOverview{
  session_id:number;
  flow_count:number;
  alert_count:number;
  attack_count:number;
  normal_count:number;
  high_critical_count:number;
  distribution:{name:string;count:number}[];
  timeline:{time:string;count:number}[];
}
