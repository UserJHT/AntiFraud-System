SUSPICIOUS_TLDS = {
    'zip', 'mov', 'xyz', 'top', 'work', 'click', 'country', 'gq', 'tk', 'ml'
}

SHORTENER_DOMAINS = {
    'bit.ly', 'goo.gl', 't.co', 'tinyurl.com', 'is.gd', 'ow.ly',
    'tiny.cc', 'rebrand.ly', 'cutt.ly'
}

RISK_KEYWORDS = {
    'login', 'verify', 'update', 'secure', 'account', 'bank', 'paypal', 'invoice', 'money',
    'pagar', 'multa', 'banco', 'conta', 'fatura', 'verificar', 'atualizar', 'seguro',
    '登入', '驗證', '更新', '安全', '銀行', '賬戶', '密碼', '短信', '验证码', '點擊', '繳費', '罰款', '凍結', '解鎖', '匯款', '快遞', '海關', '清關',
    '入錢', '過數', '拎碼', '代辦', '套現', '信用卡', '貸款', '無抵押', '刷單', '博彩', '娛樂城', '包過', '同城交友', '上門服務', '積分過期', '免費領取',
    '司法警察局', '司警', 'pj', '防騙', '反詐', '反詐騙', '舉報熱線', '緊急凍結', '核實身份', '身份驗證', '帳戶異常', '賬戶異常', '限制登入',
    '一戶通', 'macao one account', 'conta unica', '賬戶解封', '重新認證', '點擊連結', '立即處理', '逾期處理',
    '中銀澳門', '中國銀行澳門', 'boc macau', '大西洋銀行', 'bnu', '大豐銀行', 'taifung', '澳門國際銀行', 'luso', '工商銀行澳門', '工銀澳門',
    '澳門商業銀行', 'bcm', '立橋銀行', 'ocbc', '華僑永亨', '澳門電訊', 'ctm', 'mpay', '澳門通'
}

BRANDS = {
    'paypal': ['paypal.com'],
    'google': ['google.com'],
    'amazon': ['amazon.com'],
    'gov_mo': ['gov.mo', 'www.gov.mo'],
    'pj': ['pj.gov.mo'],
    'psp': ['psp.gov.mo'],
    'ctm': ['ctm.net.mo'],
    'macaupost': ['macaupost.gov.mo'],
    'boc_macau': ['www.bocmacau.com', 'bocmacau.com'],
    'bnu': ['www.bnu.com.mo', 'bnu.com.mo'],
    'taifung': ['www.taifungbank.com', 'taifungbank.com'],
    'bcm': ['www.bcm.com.mo', 'bcm.com.mo'],
    'luso': ['www.lib.com.mo', 'lib.com.mo'],
    'vk': ['vk.com', 'vk.ru'],
    'dhl': ['dhl.com', 'www.dhl.com']
}

SAFE_DOMAINS = {
    'must.edu.mo', 'www.must.edu.mo', 'dhl.com', 'www.dhl.com'
}

HOSTING_SUSPICIOUS = {
    'beget.tech'
}

MALICIOUS_DOMAINS = {
    'beget.tech'
}
