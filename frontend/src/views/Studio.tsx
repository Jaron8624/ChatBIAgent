import { useState } from 'react'
import { api } from '../lib/api'
import { Card } from '../components/ui'
import './studio.css'

type Spec = {metric:string, start:string, end:string, fiscal_start:number, grain:string}
type Point = {period:string, value:number|null, moving3:number|null, cumulative:number|null, change:number|null}
type Report = {metric:string,basis:string,tables:string[], rows:Point[], missing_days:number}
type Asset = {id:string,version:number,title:string,spec:Spec,status:string,author:number}
type Alert = {id:string,version:number,title:string,observed:Point,threshold:number}
type Group = {status:string,value:number}
const fmt = (n:number|null) => n == null ? '—' : n.toLocaleString('en-US',{maximumFractionDigits:2})
const metrics:Record<string,string> = {orders:'订单量',sales:'商品销售额',items:'商品件数',freight:'运费',canceled:'取消量',invoices:'发票数',billed:'开票金额'}
const initial = {start:'2025-01-01',end:'2026-01-01',metric:'orders',grain:'month',fiscal_start:1}

export default function Studio(){
  const [domain,setDomain] = useState('commerce')
  return <Card title="指标工作台" actions={<select aria-label="业务域" value={domain} onChange={e=>setDomain(e.target.value)}>
    <option value="commerce">电商订单</option><option value="media">媒体发票</option></select>}>
    <Analysis domain={domain} key={domain}/>
  </Card>
}

function Analysis({domain}:{domain:string}){
  const media=domain==='media'
  const [spec,set]=useState<Spec>({...initial,metric:media?'invoices':'orders'})
  const [active,select]=useState<Asset>()
  const [data,show]=useState<Report>()
  const [assets,list]=useState<Asset[]>([])
  const [alerts,inbox]=useState<Alert[]>([])
  const [groups,split]=useState<Group[]>([])
  const [period,pick]=useState('')
  const [title,setTitle]=useState('')
  const [text,search]=useState('')
  const [msg,notify]=useState('')
  const [busy,lock]=useState(false)
  const [threshold,limit]=useState(800)
  const [watch,watchSet]=useState<{version:number,threshold?:number}>({version:0})
  const [summary,explain]=useState<string[]>([])
  async function analyze(){
    const r=await request<{forecast:number,mae:number,previous_period_mae:number,backtest_n:number,drivers:{group:string,delta:number}[],funnel?:{stage:string,count:number}[]}>('insights',spec)
    const lines=['末月较上月变化 · '+r.drivers.map(d=>d.group+' '+fmt(d.delta)).join(' / '),
      '三个月均值预测下月 '+fmt(r.forecast)+'。回测 '+r.backtest_n+' 期，平均绝对误差 '+fmt(r.mae)+'，沿用上月为 '+fmt(r.previous_period_mae)]
    if(r.funnel) lines.push(r.funnel.map(f=>f.stage+' '+fmt(f.count)).join(' / '))
    if(spec.metric==='orders'){
      const c=await request<{base:string,next_month:string,buyers:number,returning:number}>('cohort',spec)
      lines.push(c.base+' 下单的 '+c.buyers+' 位买家中，'+c.returning+' 位在 '+c.next_month+' 再次下单。')
    }
    explain(lines)
  }
  const request = async <T,>(op:string,body:unknown={}) =>
    (await api.post<{result:T}>('/governance/'+domain+'/studio/'+op,body)).result
  async function run(fn:()=>Promise<void>){
    lock(true); notify('')
    try {await fn()} catch (e){notify(String(e).includes('403')?'请使用已加入该业务域且具备操作权限的账号。':String(e))}
    finally{lock(false)}
  }
  async function refresh(){
    list(await request<Asset[]>('search',{text}))
    inbox(await request<Alert[]>('inbox'))
  }
  function reset(){explain([]); watchSet({version:0});select(undefined); show(undefined); split([]); pick('')}
  function field(v:Partial<Spec>){reset(); set({...spec,...v})}
  async function load(a?:Asset){
    reset()
    if(a) set(a.spec)
    show(await request<Report>(a?'run':'query',a?{id:a.id}:spec))
    if(a) watchSet(await request('watch_status',{id:a.id}))
    select(a)
  }
  const max=Math.max(1,...(data?.rows.map(x=>x.value||0)||[]))
  return <fieldset className="studio" disabled={busy}>
    <div className="s-row">
      <label>指标<select value={spec.metric} onChange={e=>field({metric:e.target.value})}>
        {(media?['invoices','billed']:['orders','sales','items','freight','canceled']).map(k=><option value={k} key={k}>{metrics[k]}</option>)}</select></label>
      <label>开始日期<input type="date" value={spec.start} onChange={e=>field({start:e.target.value})}/></label>
      <label>结束日期（不含）<input type="date" value={spec.end} onChange={e=>field({end:e.target.value})}/></label>
      <label>汇总<select value={spec.grain} onChange={e=>field({grain:e.target.value})}>
        {Object.entries({day:'日',week:'周一至周日',month:'月',quarter:'财季',year:'财年'}).map(([k,v])=><option key={k} value={k}>{v}</option>)}</select></label>
      {['year','quarter'].includes(spec.grain)&&<label>财年起始月<input type="number" min={1} max={12} value={spec.fiscal_start} onChange={e=>field({fiscal_start:Number(e.target.value)})}/></label>}
      <button className="btn primary" onClick={()=>run(()=>load())}>执行分析</button>
      {spec.grain==='month'&&<button className="btn" onClick={()=>run(analyze)}>月度洞察</button>}
      <button className="btn" onClick={()=>run(async()=>{list(await request<Asset[]>('impact',{metric:spec.metric}))})}>关联查询</button>
      <input aria-label="共享查询名称" maxLength={80} placeholder="自定义查询名称" value={title} onChange={e=>setTitle(e.target.value)}/>
      <button className="btn" onClick={()=>run(async()=>{await request('save',{spec,title:title.trim()||metrics[spec.metric]+' · '+spec.start+' / '+spec.grain});search('');list(await request<Asset[]>('search'));notify('已提交，需另一位业务域负责人审核')})}>提交审核</button>
    </div>
    <div role="status">{busy?'正在读取…':msg}</div>
    {summary.map(line=><p key={line}>{line}</p>)}
    {data&&<>
      <p>{data.basis} · {data.tables.join(' / ')} · {data.missing_days} 天无记录。缺日或非完整周期不计算环比及三期均值。</p>
      <div className="s-table"><table><thead><tr><th>周期</th><th>{data.metric}</th><th>累计</th><th>三期均值</th><th>环比</th></tr></thead>
        <tbody>{data.rows.map(r=><tr key={r.period}>
          <td>{active?<button className="btn small" onClick={()=>run(async()=>{const v=await request<{groups:Group[]}>('drill',{id:active.id,period:r.period});split(v.groups);pick(r.period)})}>{r.period}</button>:r.period}</td>
          <td><i style={{width:Math.max(0,(r.value||0)/max*48)}}/>{fmt(r.value)}</td><td>{fmt(r.cumulative)}</td><td>{fmt(r.moving3)}</td><td>{r.change==null?'—':(r.change*100).toFixed(2)+'%'}</td>
        </tr>)}</tbody></table></div>
      {active&&<div className="s-row">点击周期查看{media?'国家':'订单状态'}分布
        <label>末期低于此值提醒<input type="number" min={0} value={threshold} onChange={e=>limit(Number(e.target.value))}/></label>
        <button className="btn" onClick={()=>run(async()=>{await request('subscribe',{id:active.id,threshold,version:watch.version});watchSet(await request('watch_status',{id:active.id}));notify('已订阅该固定区间末期')})}>{watch.threshold==null?'订阅':'更新订阅'}</button>
        {watch.threshold!=null&&<button className="btn" onClick={()=>run(async()=>{await request('unsubscribe',{id:active.id,version:watch.version});watchSet(await request('watch_status',{id:active.id}))})}>取消订阅（{watch.threshold}）</button>}
        <button className="btn" onClick={()=>run(async()=>{const r=await request<{triggered:boolean,reason?:string}>('check',{id:active.id});notify(r.reason?'末期数据不完整':r.triggered?'已触发':'未触发');await refresh()})}>立即检查</button>
      </div>}
      {active&&period&&<div className="s-row"><b>{period}</b>{groups.map(g=><span key={g.status}>{g.status} {fmt(g.value)}</span>)}
        <button className="btn" onClick={()=>run(async()=>{const v=await request<Report>('follow',{id:active.id,period,grain:'day'});reset();set({...spec,grain:'day',start:v.rows[0].period,end:new Date(Date.parse(v.rows[v.rows.length-1].period)+86400000).toISOString().slice(0,10)});show(v)})}>逐日查看</button>
      </div>}
    </>}
    <p>审批默认有效 90 天。可在同一业务域对话中输入「运行已审核查询：查询名称」。</p>
    <div className="s-row"><strong>共享查询与我的提醒</strong><input placeholder="搜索查询名称" value={text} onChange={e=>search(e.target.value)}/>
      <button className="btn" onClick={()=>run(refresh)}>刷新列表</button></div>
    {alerts.map(a=><div className="s-row" key={a.id}>{a.title} · {fmt(a.observed.value)} 低于 {a.threshold}
      <button className="btn" onClick={()=>run(async()=>{await request('resolve',{id:a.id,version:a.version});await refresh()})}>标记已处理</button></div>)}
    {assets.map(a=><div className="s-row" key={a.id}><span>{a.title} · 截至 {a.spec.end} 前 · 起始月 {a.spec.fiscal_start} · v{a.version}</span>
      <b>{a.status==='active'?'已批准':a.status==='pending'?'待审核':a.status==='expired'?'已过期':'已撤销'}</b>
      {a.status==='active'&&<button className="btn" onClick={()=>run(()=>load(a))}>运行</button>}
      {a.status!=='retired'&&<button className="btn" onClick={()=>run(async()=>{await request(a.status==='pending'?'approve':'retire',{id:a.id,version:a.version});reset();await refresh()})}>{a.status==='pending'?'批准':'撤销'}</button>}
    </div>)}
  </fieldset>
}
