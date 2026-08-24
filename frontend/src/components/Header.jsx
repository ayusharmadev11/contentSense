import { Activity, Shield } from "lucide-react";

function Header() {
  return (
    <header className="top-header">
      <div className="brand">
        <div className="brand-mark">
          <Shield size={19} strokeWidth={2.2} />
        </div>

        <div className="brand-name">
          Content<span>Sense</span>
        </div>
      </div>

      <div className="api-status">
        <span className="status-dot" />
        <Activity size={14} />
        API ONLINE
      </div>
    </header>
  );
}

export default Header;