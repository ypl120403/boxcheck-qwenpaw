"""Explicit local workbench startup. Browser requests use a secret, loopback-only URL."""
from http.server import HTTPServer
import secrets
import threading

MAX_SESSIONS=4

class Workbenches:
    def __init__(self):
        self.entries={}
        self.lock=threading.Lock()

    @staticmethod
    def key(call):
        identity=call.identity
        if not call.session_id:
            raise ValueError('A named QwenPaw session is required.')
        return (call.workspace_id,call.session_id,identity.user_id,identity.channel)

    def open(self,call):
        # Loaded from the standalone ZIP, not the caller's working directory.
        from .boxcheck_review_ui import Handler, ReviewSession
        key=self.key(call)
        with self.lock:
            if key in self.entries:
                server,_=self.entries[key]
                return f"http://{server.host}{server.prefix}"
            if len(self.entries)>=MAX_SESSIONS:
                raise ValueError('Four workbenches are open; close one before opening another.')
            class LocalServer(HTTPServer):
                def get_request(self):
                    connection,addr=super().get_request()
                    connection.settimeout(10)
                    return connection,addr
            server=LocalServer(('127.0.0.1',0),Handler)
            server.host=f'127.0.0.1:{server.server_port}'
            server.prefix='/'+secrets.token_urlsafe(24)+'/'
            server.scratch=None
            server.session=ReviewSession()
            thread=threading.Thread(target=server.serve_forever,kwargs={'poll_interval':.1},daemon=True)
            try:thread.start()
            except BaseException:
                server.server_close();raise
            self.entries[key]=(server,thread)
            return f'http://{server.host}{server.prefix}'

    def close(self,call):
        with self.lock:
            key=self.key(call)
            entry=self.entries.get(key)
            if entry and entry[0].session.receipt is not None:
                raise ValueError("当前报告仍授权对话使用；不要在问答中关闭。请在本地工作台取消授权并重新打开报告后再关闭。")
            entry=self.entries.pop(key,None)
        if entry:self._stop(entry)
        return bool(entry)

    @staticmethod
    def _stop(entry):
        server,thread=entry
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        if thread.is_alive():raise RuntimeError('Workbench thread did not stop.')

    def close_all(self):
        with self.lock:
            entries=list(self.entries.values());self.entries.clear()
        for entry in entries:self._stop(entry)

REASON={
    'duplicates':'重复框',
    'localization_error':'重叠不足',
    'background':'没有重叠标注',
    'wrong_class_matched':'匹配但类别错误',
    'wrong_class_overlap':'与错误类别标注重叠',
    'assignment_conflict':'匹配分配冲突',
    'no_overlap':'未与预测重叠'
}
def answer_review(review,kind,run=None,box_id=None):
    """Only the deterministic, selected report may supply claims."""
    source='、'.join(review.get('sources',())) or '未记录文件名；无法提供真实路径'
    lead=f"图 {review['image_id']}；规则 {review['rule']}；IoU={review['iou_threshold']}；conf={review['confidence_threshold']}；浏览器所选文件名：{source}。"
    if kind in ('summary','changes'):
        counts='；'.join(f"{r['name']} TP={r['counts']['tp']} FP={r['counts']['fp']} FN={r['counts']['fn']}" for r in review['runs'])
        fixed='、'.join(review['fixed']) or '无'
        regressed='、'.join(review['regressed']) or '无'
        before,after=(r["name"] for r in review["runs"])
        answer=lead+counts+f"；修复漏检：{fixed}；新增漏检：{regressed}。人工标注未改变。"
        if review["fixed"]:answer+=f"修复指同一标注由{before}漏检→{after}正确匹配。"
        if review["regressed"]:answer+=f"新增漏检指同一标注由{before}正确匹配→{after}漏检。"
        # New optional snapshot fields; preserve historical receipts.
        if review.get("rule_flip_text"):answer+=review["rule_flip_text"]
        if review.get("diagnostic_advice"):answer+=review["diagnostic_advice"]
        return answer
    if kind!='item' or not isinstance(run,str) or not isinstance(box_id,str):
        raise ValueError('逐框查询需明确预测路名和框号。')
    lane=next((r for r in review['runs'] if r['name']==run),None)
    if lane is None:raise ValueError('报告中没有该预测路，拒绝猜测。')
    # Prediction IDs and GT IDs occupy separate namespaces; ambiguous evidence
    # must never be silently attributed to one of them.
    pred=next((p for p in lane['predictions'] if p['id']==box_id),None)
    truth=next((g for g in lane['ground_truth'] if g['id']==box_id),None)
    if pred and truth:raise ValueError('框号同时属于标注及预测，不能确定归属。')
    for rows,key in ((lane['false_positives'],'prediction_id'),(lane['misses'],'ground_truth_id')):
        row=next((x for x in rows if x[key]==box_id),None)
        if row:
            reason=REASON.get(row['kind'],row['kind'])
            a=f"{lead}{run} 框 {box_id}：{reason}；标注 {row.get('ground_truth_id') or '无'}；预测 {row.get('prediction_id') or '无'}；IoU={row.get('iou') if row.get('iou') is not None else '无'}。"
            if row['kind']=='duplicates':
                owner=next((x['prediction_id'] for x in lane['matches'] if x['correct_class'] and x['ground_truth_id']==row['ground_truth_id']),None)
                if owner is None:raise ValueError('无法证实正确匹配的占用者。')
                # Give a complete human sentence rather than terse linked fields:
                # free-form models previously misread the owner as a prediction
                # matched to another prediction and omitted the 1 FP accounting.
                g=row["ground_truth_id"]
                return lead+(f"{run} 路预测框 {box_id} 是重复框，计为 1 个 FP（误报），不是 TP。"
                             f"它与人工标注 {g} 的 IoU={row['iou']}；但 {g} 已由正确预测框 {owner} 一对一匹配。"
                             f"因此 {box_id} 未获得该标注的匹配，不能再次计为正确检测。"
                             "这只是报告的检测误差归因，没有 NMS 执行证据，不评价模型能力，不推断训练原因。")
            return a+"这是诊断归因，不推断模型训练原因。"
    for row in lane['matches']:
        if row['correct_class'] and box_id in (row['prediction_id'],row['ground_truth_id']):
            return lead+f"{run} 框 {box_id}：正确匹配；标注 {row['ground_truth_id']}；预测 {row['prediction_id']}；IoU={row['iou']}。同名框仅在所属预测路中有效；未查询的框不枚举。"
    raise ValueError('报告中没有该框号的完整证据，拒绝猜测。')
